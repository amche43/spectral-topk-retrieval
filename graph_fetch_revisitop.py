"""Download the public RevisitOP MATLAB data via checked HTTPS byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen


BASE = 'https://cmp.felk.cvut.cz/revisitop/data'
DEST = Path(os.environ.get('SPECTRAL_REVISIT_DATA',
                           Path(__file__).resolve().parent/'.graph_revisitop'))
DATASETS = ('roxford5k','rparis6k')
CHUNK = 512_000
SHA256 = {
    'gnd_roxford5k.mat': '7954f7c9d8036840531fb1d82b28e169c7619312fb7816cd74152137b53ee7bc',
    'gnd_rparis6k.mat': '62fc4174d96291156fcde0703757c8ceb6f865bda27daf3ee7b38b9c04a8aaf9',
    'roxford5k_resnet_rsfm120k_gem.mat':
        '469b19362b171ce0acec6882a378f46544a2e9f225bcc55df2fe84a2bbb14667',
    'rparis6k_resnet_rsfm120k_gem.mat':
        'b82b7bb3c839de467c916e572aa9006b4196affd76af7ba9a111efba4f431fc7',
}


def valid(file, public_name):
    if not file.is_file():
        return False
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == SHA256[public_name]


def get(url, start, end):
    request = Request(f'{url}?start={start}&end={end}',
                      headers={'Range':f'bytes={start}-{end-1}'})
    with urlopen(request,timeout=22) as response:
        header = response.headers.get('Content-Range','')
        span = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',header)
        if not span:
            raise ValueError(f'Unexpected response for {url}: {header}')
        first,last,total = map(int,span.groups())
        data = response.read()
        if first!=start or last!=min(end,total)-1 or len(data)!=last-first+1:
            raise ValueError(f'Incomplete byte range {header} for {url}')
        return total,data


def retry(url,start,end):
    for attempt in range(3):
        try:
            return get(url,start,end)
        except (OSError,ValueError):
            if attempt==2:
                raise


def fetch(folder,name):
    file = (DEST/name).with_suffix('.verified.mat')
    partial = (DEST/name).with_suffix('.part')
    if valid(file,name):
        print(name,file.stat().st_size,'SHA-256 verified',flush=True)
        return
    url = f'{BASE}/{folder}/{name}'
    total,_ = retry(url,0,256)
    prior = DEST/name
    if valid(prior,name):
        partial = prior
    if not valid(partial,name):
        with partial.open('wb') as output, ThreadPoolExecutor(12) as pool:
            offsets = range(0,total,CHUNK)
            chunks = pool.map(lambda start:retry(url,start,min(start+CHUNK,total)),offsets)
            for found,data in chunks:
                if found!=total:
                    raise ValueError(f'File changed during download: {url}')
                output.write(data)
    if not valid(partial,name):
        raise ValueError(f'SHA-256 mismatch for {name}')
    partial.replace(file)
    print(name,total,'SHA-256 verified',flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    for dataset in DATASETS:
        fetch(f'datasets/{dataset}',f'gnd_{dataset}.mat')
        fetch('features',f'{dataset}_resnet_rsfm120k_gem.mat')
