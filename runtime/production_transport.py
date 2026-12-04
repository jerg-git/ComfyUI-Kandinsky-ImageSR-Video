"""Exact float32 output transport. Windows production uses a bounded file-backed ring.
POSIX retains the existing direct mapping; its returned tensor retains the buffer owner.
Ring output is copied into ordinary parent-owned CPU storage before acknowledging reuse.
"""
import mmap, os, math, uuid, time
from pathlib import Path
import torch
import numpy as np


def create(root, shape, *, file_backed=False):
    shape=tuple(map(int,shape))
    size=math.prod(shape)*4
    if len(shape)!=4 or min(shape)<=0 or shape[-1]!=3:raise ValueError('Invalid output mapping shape')
    name='kandinsky-'+uuid.uuid4().hex
    if os.name=='nt' and not file_backed:
        mapping=mmap.mmap(-1,size,tagname=name,access=mmap.ACCESS_WRITE)
        desc=dict(kind='named',name=name,shape=list(shape),size=size)
    else:
        path=Path(root)/(name+'.map')
        with path.open('xb+') as f:
            f.truncate(size)
            mapping=mmap.mmap(f.fileno(),size,access=mmap.ACCESS_WRITE)
        desc=dict(kind='file',name=path.name,shape=list(shape),size=size)
    try:
        from .production_diagnostics import track_mapping
    except ImportError:
        from production_diagnostics import track_mapping
    track_mapping(mapping,desc['name'],size)
    return torch.frombuffer(mapping,dtype=torch.float32).reshape(shape),desc


def attach(root,desc,shape):
    shape=tuple(shape)
    size=math.prod(shape)*4
    if tuple(desc['shape'])!=shape or desc['size']!=size or size<=0:raise ValueError('Mapping size mismatch')
    name=desc['name']
    if not isinstance(name,str) or not name.startswith('kandinsky-') or Path(name).name!=name:raise ValueError('Invalid mapping name')
    if os.name=='nt' and desc['kind']=='named':
        mapping=mmap.mmap(-1,size,tagname=name,access=mmap.ACCESS_WRITE)
    elif desc['kind']=='file':
        with (Path(root)/name).open('r+b') as f:
            if os.fstat(f.fileno()).st_size!=size:raise ValueError('Mapping file size mismatch')
            mapping=mmap.mmap(f.fileno(),size,access=mmap.ACCESS_WRITE)
    else:raise ValueError('Unsupported mapping transport')
    return torch.frombuffer(mapping,dtype=torch.float32).reshape(shape)


def release_name(root,desc):
    if desc and desc['kind']=='file':(Path(root)/desc['name']).unlink(missing_ok=True)


class FrameSink:
    def __init__(self,tensor):
        self.tensor=tensor
        self.array=tensor.numpy()
        self.count=0
        self.copy_s=0.
    def __call__(self,i,y):
        if i!=self.count or i>=len(self.tensor) or y.dtype!=torch.float32 or y.device.type!='cpu' or tuple(y.shape)!=tuple(self.tensor[i:i+1].shape):raise RuntimeError('Invalid shared output frame')
        start=time.perf_counter()
        np.copyto(self.array[i:i+1],y.detach().numpy(),casting="no")
        self.copy_s+=time.perf_counter()-start
        self.count+=1


RING_SLOTS=2
ACK_TIMEOUT=60.0


def create_ring(root, shape):
    shape=tuple(map(int,shape))
    if len(shape)!=4 or min(shape)<=0 or shape[-1]!=3:raise ValueError('Invalid ring output shape')
    slots=min(RING_SLOTS,shape[0])
    tensor,desc=create(root,(slots,*shape[1:]),file_backed=True)
    desc.update(transport='ring-v1',output_shape=list(shape))
    return tensor,desc


def ack_path(root,chunk,index):
    return Path(root)/f'{chunk}.ack.{index}'


class RingReceiver:
    def __init__(self,staging,result,root,chunk):
        self.staging=staging.numpy()
        self.result=result.numpy()
        self.root=root
        self.chunk=chunk
        self.count=0
        self.copy_s=0.
        if tuple(staging.shape[1:])!=tuple(result.shape[1:]) or staging.dtype!=torch.float32 or result.dtype!=torch.float32:raise ValueError('Invalid ring receiver shape')
    def receive(self,index):
        if index!=self.count or index>=len(self.result):raise RuntimeError('Invalid ring receive order')
        tick=time.perf_counter()
        np.copyto(self.result[index],self.staging[index%len(self.staging)],casting='no')
        self.copy_s+=time.perf_counter()-tick
        # Acknowledgement is created only after the exact copy has completed.
        ack_path(self.root,self.chunk,index).touch(exist_ok=False)
        self.count+=1


class RingSink:
    def __init__(self,tensor,shape,root,chunk):
        self.tensor=tensor
        self.array=tensor.numpy()
        self.shape=tuple(shape)
        self.root=root
        self.chunk=chunk
        self.count=0
        self.copy_s=0.
        self.wait_s=0.
        if tuple(tensor.shape)!=(min(RING_SLOTS,self.shape[0]),*self.shape[1:]):raise ValueError('Invalid ring sink shape')
    def __call__(self,i,y):
        if i!=self.count or i>=self.shape[0] or y.dtype!=torch.float32 or y.device.type!='cpu' or tuple(y.shape)!=(1,*self.shape[1:]):raise RuntimeError('Invalid bounded output frame')
        slots=len(self.tensor)
        if i>=slots:
            tick=time.monotonic()
            while not ack_path(self.root,self.chunk,i-slots).exists():
                if time.monotonic()-tick>ACK_TIMEOUT:raise TimeoutError('Parent did not acknowledge bounded output frame')
                time.sleep(.005)
            self.wait_s+=time.monotonic()-tick
        tick=time.perf_counter()
        np.copyto(self.array[i%slots:i%slots+1],y.detach().numpy(),casting='no')
        self.copy_s+=time.perf_counter()-tick
        self.count+=1


def make_sink(root,desc,shape,chunk):
    shape=tuple(shape)
    if desc.get('transport')=='ring-v1':
        if tuple(desc['output_shape'])!=shape or desc['kind']!='file':raise ValueError('Invalid bounded output descriptor')
        return RingSink(attach(root,desc,(min(RING_SLOTS,shape[0]),*shape[1:])),shape,root,chunk)
    return FrameSink(attach(root,desc,shape))


def sink_report(sink,shape):
    report={'kind':'shared-mmap-float32','frames':sink.count,'bytes':math.prod(shape)*4,'child_copy_s':sink.copy_s}
    if isinstance(sink,RingSink):
        report.update(kind='bounded-file-ring-float32',staging_bytes=sink.tensor.numel()*4,child_wait_s=sink.wait_s)
    return report
