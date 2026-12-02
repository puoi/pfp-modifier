"""Reconstruit data/smb3.json : numéro SMB Gen3 -> adresse de ses métadonnées.

Les SMB Gen3 (Solana) n'ont pas d'adresse d'image prévisible à partir du numéro : chaque NFT a son propre
fichier de métadonnées sur Irys/Arweave. On lit donc une fois les comptes de métadonnées Metaplex de la collection
(autorité de mise à jour MonkeDAO Gen3) via le RPC public de Solana, et on garde « numéro -> identifiant Irys »
des métadonnées, puis on lit chaque fichier de métadonnées pour garder aussi l'identifiant de l'image.
L'app télécharge alors directement l'image (une seule requête ; repli sur le CDN de Magic Eden si le réseau
bloque datasprite-cdn.com, le CDN vers lequel Irys redirige). Reprend là où il s'est arrêté.

À relancer de temps en temps (nouveaux tonneaux ouverts) : python index-smb3.py
"""
import base64, concurrent.futures, datetime, json, os, re, socket, struct, time, urllib.request

RPC = 'https://api.mainnet-beta.solana.com'
METADATA_PROGRAM = 'metaqbxxUerdq28cj1RbAWkYQm3ybzjb6a8bt518x1s'
GEN3_AUTHORITY = 'GfELr1GA9bLmgiMymUm7h8nDkZLG2Ls6txSsANopeVEW'
IRYS = 'https://gateway.irys.xyz/'

body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'getProgramAccounts', 'params': [METADATA_PROGRAM, {
    'encoding': 'base64',
    'dataSlice': {'offset': 65, 'length': 254},  # nom (4+32), symbole (4+10), uri (4+200)
    'filters': [{'memcmp': {'offset': 1, 'bytes': GEN3_AUTHORITY}}],
}]}).encode()
req = urllib.request.Request(RPC, data=body, headers={'Content-Type': 'application/json', 'User-Agent': 'pfp-modifier-index'})
accounts = json.load(urllib.request.urlopen(req, timeout=300))['result']

def read_str(b, off):
    n = struct.unpack_from('<I', b, off)[0]
    return b[off + 4:off + 4 + n].decode('utf-8', 'replace').rstrip('\x00'), off + 4 + n

meta = {}
for a in accounts:
    b = base64.b64decode(a['account']['data'][0])
    name, o = read_str(b, 0)
    _sym, o = read_str(b, o)
    uri, o = read_str(b, o)
    m = re.fullmatch(r'SMB Gen3 #(\d+)', name.strip())
    if not m or not uri:
        continue  # tonneaux pas encore ouverts, objets annexes
    meta[int(m.group(1))] = uri[len(IRYS):] if uri.startswith(IRYS) else uri

root = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(root, 'data', 'smb3.json')

# Certains résolveurs DNS (VPN, filtres) ne connaissent pas datasprite-cdn.com : repli sur DNS-over-HTTPS.
# Tous les sous-domaines *.datasprite-cdn.com pointent vers les mêmes adresses : une seule résolution suffit.
_getaddrinfo = socket.getaddrinfo
_cdn_ip = []
def _resolve(host, *args, **kw):
    if not (isinstance(host, str) and host.endswith('.datasprite-cdn.com')):
        return _getaddrinfo(host, *args, **kw)
    if not _cdn_ip:
        try:
            _cdn_ip.append(_getaddrinfo('datasprite-cdn.com', 443)[0][4][0])
        except socket.gaierror:
            q = urllib.request.Request('https://cloudflare-dns.com/dns-query?type=A&name=datasprite-cdn.com',
                                       headers={'accept': 'application/dns-json'})
            ans = json.load(urllib.request.urlopen(q, timeout=20)).get('Answer', [])
            _cdn_ip.append(next(a['data'] for a in ans if a['type'] == 1))
    return _getaddrinfo(_cdn_ip[0], *args, **kw)
socket.getaddrinfo = _resolve

# reprise : une image déjà trouvée pour le même fichier de métadonnées est gardée
old = json.load(open(out_path, encoding='utf-8')) if os.path.exists(out_path) else {}
images = {int(k): v for k, v in old.get('image', {}).items()
          if old.get('meta', {}).get(k) == meta.get(int(k))}

def get(url, tries=6):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'pfp-modifier-index'})
            return urllib.request.urlopen(req, timeout=40).read()
        except Exception:
            time.sleep(2 + attempt * 2)
    raise RuntimeError('échec : ' + url)

B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def cdn(item_id):
    """Adresse directe sur le CDN vers lequel gateway.irys.xyz redirige (sous-domaine = id en base32), bien plus rapide."""
    v = 0
    for c in item_id:
        v = v * 58 + B58.index(c)
    sub = base64.b32encode(v.to_bytes(32, 'big')).decode().lower().rstrip('=')
    return f'https://{sub}.mainnet-1.datasprite-cdn.com/{item_id}/'

def one(n):
    uri = meta[n] if meta[n].startswith('http') else cdn(meta[n])
    img = json.loads(get(uri)).get('image', '')
    return n, img[len(IRYS):] if img.startswith(IRYS) else None

def save():
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out = {
        'updated': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'base': IRYS,
        'count': len(meta),
        'meta': {str(k): meta[k] for k in sorted(meta)},
        'image': {str(k): images[k] for k in sorted(images)},
    }
    with open(out_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')

todo = [n for n in sorted(meta) if n not in images]
print(f"{len(meta)} SMB Gen3 révélés (n° {min(meta)} à {max(meta)}), {len(todo)} images à trouver", flush=True)
done = 0
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    for fut in concurrent.futures.as_completed([pool.submit(one, n) for n in todo]):
        try:
            n, img = fut.result()
            if img:
                images[n] = img
        except Exception as err:
            print(err, flush=True)
        done += 1
        if done % 500 == 0:
            save()
            print(f'{done}/{len(todo)}', flush=True)
save()
print(f"{len(images)} images sur {len(meta)} SMB Gen3", flush=True)
