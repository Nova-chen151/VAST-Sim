"""Stream framed AlpaSim records using the container's generated protobufs."""
from struct import unpack
from alpasim_grpc.v0.logging_pb2 import LogEntry

def records(path):
    with path.open("rb") as f:
        while header:=f.read(4):
            if len(header)!=4: raise ValueError("Incomplete ASL length header")
            size,=unpack(">L",header)
            data=f.read(size)
            if len(data)!=size: raise ValueError("Incomplete ASL message")
            yield LogEntry.FromString(data)
