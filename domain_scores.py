"""Join unthresholded released K562 ABC/rE2G predictions to held-out CRISPR pairs.

python domain_scores.py --features data/external_features.tsv --cache raw/encode \
    --output results/domain_scores.tsv

One row per CRISPR pair; missing/ambiguous matches stay empty. The output audit file
records the mapping decision for each pair without accessing experimental outcomes.
"""
import argparse
import hashlib
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

# Public ENCSR627ANP metadata: release file, S3 key, bytes, MD5, gene and score headers.
FILES = {
    'abc': ('ENCFF681DDZ','84a82df8-6171-4500-a1ca-7b85ceca3865',
            408420139,'c03f0239d9f83476bd19ac88496624d8','TargetGeneEnsembl_ID','ABC.Score'),
    're2g': ('ENCFF970QAX','cf85c4c3-db50-4dc8-aff4-d37d0d0db6d6',
             333743457,'935d4418891babd748cd74dc074cf73f','TargetGeneEnsemblID','Score'),
}
COORD = ['chrom','chromStart','chromEnd','measuredGeneEnsemblId','CellType']
def verified(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f'Incorrect byte count for {path}')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != expected:
            raise ValueError(f'Incorrect ENCODE checksum for {path}')

def download(cache, spec):
    accession, key, size, md5, *_ = spec
    cache.mkdir(parents=True,exist_ok=True)
    path = cache/f'{accession}.bed.gz'
    if not path.exists():
        address = f'https://encode-public.s3.amazonaws.com/2024/06/06/{key}/{path.name}'
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as tmp:
            scratch = Path(tmp.name)
        try:
            with urlopen(address, timeout=120) as h, scratch.open('wb') as out:
                shutil.copyfileobj(h,out,length=1<<20)
            verified(scratch,size,md5)
            os.replace(scratch,path)
        finally:
            scratch.unlink(missing_ok=True)
    else:
        verified(path,size,md5)
    return path

def match(table, ref, gene, score):
    targets = defaultdict(list)
    for chrom, lo, hi, ensg, cell, rid in table[COORD+['row_id']].itertuples(index=False,name=None):
        if cell != 'K562' or int(hi) <= int(lo):
            raise ValueError(f'Check K562 interval for {rid}')
        targets[chrom,ensg].append((int(lo),int(hi),rid))
    genes = set(table.measuredGeneEnsemblId)
    hits = defaultdict(dict)
    cols = ['#chr','start','end',gene,'CellType',score]
    # Limit memory to one parsed chunk and overlapping intervals of queried pairs.
    for part in pd.read_csv(ref,sep='\t',usecols=cols,chunksize=100_000):
        rows = part.loc[part[gene].isin(genes) & part.CellType.eq('K562'),cols]
        for chrom,lo,hi,ensg,_,s in rows.itertuples(index=False,name=None):
            if not math.isfinite(s):
                continue
            for a,b,rid in targets.get((chrom,ensg),()):
                if lo < b and a < hi:
                    hits[rid].setdefault((lo,hi),set()).add(s)
    records = []
    for rid,lo,hi in table[['row_id','chromStart','chromEnd']].itertuples(index=False,name=None):
        intervals = hits.get(rid,{})
        exact = intervals.get((lo,hi))
        scores = exact if exact is not None else (
            next(iter(intervals.values())) if len(intervals)==1 else set())
        if len(scores)==1:
            method = 'exact' if exact is not None else 'unique_overlap'
            value = next(iter(scores))
        else:
            method = 'ambiguous' if intervals else 'unmatched'
            value = float('nan')
        records.append((rid,value,method,len(intervals)))
    return records

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,default=Path('data/external_features.tsv'))
    p.add_argument('--cache',type=Path,default=Path('raw/encode'))
    p.add_argument('--output',type=Path,default=Path('results/domain_scores.tsv'))
    args = p.parse_args()
    data = pd.read_csv(args.features,sep='\t',usecols=COORD+['row_id'])
    if data.isna().any().any() or data.row_id.duplicated().any() or data.duplicated(COORD).any():
        raise ValueError('Expected unique, complete CRISPR pairs')
    if not data['row_id'].equals(data[COORD].astype(str).agg('|'.join,axis=1)):
        raise ValueError('Unexpected row_id; verify GRCh38 and gene key')
    out = data[['row_id']].copy()
    audit = data[['row_id']].copy()
    for name,spec in FILES.items():
        path = download(args.cache,spec)
        rows = match(data,path,spec[-2],spec[-1])
        scores = pd.DataFrame(rows,columns=['row_id',name,'method','overlap_count'])
        out[name] = scores[name]
        for c in ['method','overlap_count']:
            audit[name+'_'+c] = scores[c]
        print(name, scores.method.value_counts().to_dict(), flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    audit_path = args.output.with_name(args.output.stem+'_audit.tsv')
    audit.to_csv(audit_path,sep='\t',index=False)
    out.to_csv(args.output,sep='\t',index=False,na_rep='')
    print(f'Complete-score intersection: {out.dropna().shape[0]} of {len(out)}')
if __name__=='__main__':
    main()
