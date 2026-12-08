import urllib.request, pathlib, concurrent.futures
urls={
'eefp.zip':'https://codeload.github.com/gmum/rethinking-calibration-for-eenns/zip/refs/heads/main',
'eefp.pdf':'https://raw.githubusercontent.com/mlresearch/v306/main/assets/kubaty26a/kubaty26a.pdf',
'cic.html':'https://www.mdpi.com/2571-905X/9/5/109',
'uci_har.zip':'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'}
def get(item):
 name,url=item
 try:
  p=pathlib.Path('data/raw')/name
  with urllib.request.urlopen(url, timeout=50) as r: p.write_bytes(r.read())
  return name,p.stat().st_size
 except Exception as e: return name,str(e)
for result in concurrent.futures.ThreadPoolExecutor(4).map(get, urls.items()): print(result,flush=True)
