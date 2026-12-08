"""detok.py GGUF IDS... - print the text of token ids using the GGUF's own vocabulary (byte-level BPE)."""
import sys
from gguf import GGUFReader

def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

r = GGUFReader(sys.argv[1])
f = r.fields["tokenizer.ggml.tokens"]
toks = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
bd = byte_decoder()
ids = [int(x) for a in sys.argv[2:] for x in a.replace(",", " ").split()]
out = bytearray()
for i in ids:
    t = toks[i]
    if t.startswith("<|") and t.endswith("|>"):
        out += t.encode()
    else:
        out += bytes(bd.get(ch, ord("?")) for ch in t)
print(out.decode("utf-8", errors="replace"))
