"""Reference FASTA and GTF helpers used for the ClinVar159 cohort."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import gzip
import re
from collections import defaultdict


def reverse_complement(s): return s.translate(str.maketrans('ACGTRYKMSWBDHVNacgtrykmswbdhvn','TGCAYRMKSWVHDBNtgcayrmkswvhdbn'))[::-1]


def require(ok, reason):
    if not ok: raise ValueError(reason)


class Fasta:
    def __init__(self,path):
        self.f = open(path,'rb')
        self.index = {}
        with open(str(path)+'.fai') as f:
            for line in f:
                a=line.rstrip().split('\t'); self.index[a[0]]=tuple(map(int,a[1:5]))
    def fetch(self,chrom,start,end):
        require(chrom in self.index,'chromosome_unresolved')
        length,offset,bases,width=self.index[chrom]
        require(1 <= start <= end <= length,'fasta_bounds')
        p=start-1; out=[]
        while p<end:
            n=min(end-p,bases-p%bases)
            self.f.seek(offset+(p//bases)*width+p%bases)
            out.append(self.f.read(n).decode('ascii')); p+=n
        return ''.join(out).upper()


def kozak(seq,i):
    if i<3 or i+3>=len(seq): return None
    if seq[i-3] not in 'ACGT' or seq[i+3] not in 'ACGT': return None
    return int(seq[i-3] in 'AG')+int(seq[i+3]=='G')


def read_gtf(path,wanted):
    models={}; stable=defaultdict(list)
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'): continue
            a=line.rstrip().split('\t')
            attrs=defaultdict(list)
            for k,v in re.findall(r'(\w+) "([^"]*)"',a[8]): attrs[k].append(v)
            tid=attrs.get('transcript_id',[''])[0]
            if not tid or tid.split('.')[0] not in wanted: continue
            if tid not in models:
                models[tid]={'chrom':a[0],'strand':a[6],'gene_id':attrs.get('gene_id',[''])[0],
                             'tags':set(),'exon':[],'CDS':[],'start_codon':[],'stop_codon':[]}
                stable[tid.split('.')[0]].append(tid)
            tx=models[tid]
            require(tx['chrom']==a[0] and tx['strand']==a[6],'inconsistent_GTF_transcript')
            tx['tags'].update(attrs.get('tag',[]))
            if a[2]=='Selenocysteine' or attrs.get('transl_except') or attrs.get('exception'): tx['recoding']=True
            if a[2] in ('exon','CDS','start_codon','stop_codon'): tx[a[2]].append((int(a[3]),int(a[4]),a[7]))
    return models,stable
