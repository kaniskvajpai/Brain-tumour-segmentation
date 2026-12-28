"""Reproduce the fixed 40-case convenience pilot using verified HTTP ranges.

The official uncompressed MSD archive layout is verified with tar header checksums,
metadata and one ETag. No raw data is embedded or redistributed. Run only once
into data/msd-range40. This subset is not a random sample of all 484 cases.
"""
import json,re,tarfile,time,urllib.request
from pathlib import Path
URL="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
N=40
CHUNK=16*1024*1024
def request(start,end,etag=None):
    headers={"Range":f"bytes={start}-{end}"}
    if etag: headers["If-Match"]=etag
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=90) as r:
                expected=f"bytes {start}-{end}/"
                assert r.status==206 and r.headers["Content-Range"].startswith(expected)
                data=r.read(end-start+1)
                assert len(data)==end-start+1
                return data,r.headers["ETag"],int(r.headers["Content-Range"].rsplit("/",1)[1])
        except Exception as e:
            print("range retry",start,end,str(e),flush=True)
            if i==3:raise
            time.sleep(i+1)
first,etag,total=request(0,CHUNK-1)
print("Source",etag,total,flush=True)
root=Path("data/msd-range40")
root.mkdir(parents=True,exist_ok=False)
(root/"imagesTr").mkdir();(root/"labelsTr").mkdir()
class Reader:
    def __init__(self):
        self.pos=0;self.buf=first;self.start=0
    def read(self,n):
        parts=[]
        while n and self.pos<total:
            if not(self.start<=self.pos<self.start+len(self.buf)):
                self.start=self.pos
                self.buf,tag,_=request(self.pos,min(total-1,self.pos+CHUNK-1),etag)
                assert tag==etag
            k=min(n,len(self.buf)-(self.pos-self.start))
            parts.append(self.buf[self.pos-self.start:self.pos-self.start+k])
            self.pos+=k;n-=k
        return b"".join(parts)
selected=[]
with tarfile.open(fileobj=Reader(),mode="r|") as t:
    for m in t:
        if not m.isfile():continue
        if m.name=="Task01_BrainTumour/dataset.json":
            raw=t.extractfile(m).read()
            meta=json.loads(raw)
            assert meta["numTraining"]==484 and meta["licence"]=="CC-BY-SA 4.0"
            expected={Path(i["image"]).name for i in meta["training"]}
            assert len(expected)==484
            (root/"dataset.json").write_bytes(raw)
        elif re.fullmatch(r"Task01_BrainTumour/imagesTr/BRATS_\d+\.nii\.gz",m.name):
            name=Path(m.name).name
            assert name in expected and name not in selected
            payload=t.extractfile(m).read()
            assert payload[:2]==b"\x1f\x8b" and len(payload)==m.size
            (root/"imagesTr"/name).write_bytes(payload)
            selected.append(name)
            print("image",len(selected),name,len(payload),flush=True)
            if len(selected)==N:break
assert len(selected)==N
# The official tar is uncompressed; the labels are at the end. Validate
# 512-byte aligned, checksummed headers and extract only selected labels.
tail_size=32*1024*1024
start=total-tail_size
assert start%512==0
chunks=[]
for offset in range(start,total,CHUNK):
    p,tag,_=request(offset,min(total-1,offset+CHUNK-1),etag);assert tag==etag;chunks.append(p)
tail=b"".join(chunks)
found=set();all_labels=set()
for i in range(0,len(tail)-512,512):
    if not tail.startswith(b"Task01_BrainTumour/labelsTr/BRATS_",i):continue
    try: h=tarfile.TarInfo.frombuf(tail[i:i+512],"utf-8","strict")
    except tarfile.HeaderError:continue
    if not (h.isfile() and re.fullmatch(r"Task01_BrainTumour/labelsTr/BRATS_\d+\.nii\.gz",h.name)):continue
    name=Path(h.name).name
    if i+512+h.size>len(tail):continue
    all_labels.add(name)
    if name in selected:
        payload=tail[i+512:i+512+h.size]
        assert payload[:2]==b"\x1f\x8b" and name not in found
        (root/"labelsTr"/name).write_bytes(payload)
        found.add(name)
print("label count in tail",len(all_labels),"selected matches",len(found),flush=True)
assert len(all_labels)==484 and found==set(selected)
(root/"selection.json").write_text(json.dumps({"source":URL,"source_etag":etag,"source_size":total,"scope":"msd-task01","method":"first 40 official training-image members in archive order, convenience sample, all matching labels", "selected":selected,"licence":"CC-BY-SA 4.0"},indent=2))
print("Real 40-case image/mask pilot downloaded and metadata checked.",flush=True)
