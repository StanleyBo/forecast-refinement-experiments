from pathlib import Path
import hashlib,sys,zipfile
key='inputs/G3/test_outcomes.tar'
with zipfile.ZipFile(sys.argv[1]) as z:
    blob=z.read(key)
assert hashlib.sha256(blob).hexdigest()=='2173b393dc75f014ab5751e27ec5a3fd16466e2d48ad9f704f0efc794cf537a7'
p=Path(__file__).resolve().parent/key
p.parent.mkdir(parents=True,exist_ok=True)
p.write_bytes(blob)
