"""Bounded, read-only AMDGPU telemetry for the URI RC4 screen."""
import re
from pathlib import Path

MIB = 1048576
VRAM_RESERVE = 512 * MIB
GTT_RESERVE = 2048 * MIB
# A test envelope, not an estimate of spill or a production safety limit.
GTT_GROWTH_LIMIT = 2048 * MIB
JUNCTION_LIMIT = 101000
UNITS = {None: 1, 'KiB': 1024, 'MiB': MIB}

def size(value):
    match = re.fullmatch(r'([0-9]+)(?:\s+(KiB|MiB))?', value)
    if match is None:
        return None
    return int(match[1]) * UNITS[match[2]]

def drm_clients(fdinfo, pci):
    """Individual DRM clients seen by this process; shared BOs are not summed."""
    clients = {}
    try:
        for entry in sorted(Path(fdinfo).iterdir()):
            if not entry.name.isascii() or not entry.name.isdecimal():
                continue
            try:
                fields = {}
                for line in entry.read_text(errors='replace').splitlines():
                    k, sep, value = line.partition(':')
                    if sep and k.startswith('drm-'):
                        fields[k] = value.strip()
            except FileNotFoundError:
                continue  # Server closed the fd during sampling.
            cid = fields.get('drm-client-id', '')
            if (fields.get('drm-driver') != 'amdgpu' or fields.get('drm-pdev') != pci
                    or not re.fullmatch('[0-9]+', cid)):
                continue
            record = clients.setdefault(int(cid), {})
            for region in ('gtt', 'vram', 'cpu'):
                raw = fields.get('drm-resident-' + region, fields.get('drm-memory-' + region, ''))
                val = size(raw)
                if val is not None:
                    record[region] = max(val, record.get(region, 0))
    except OSError:
        # Incomplete visibility is not evidence of zero process memory.
        return None
    return {cid:value for cid,value in clients.items() if value} or None

def guard(vram_total, vram, gtt_total, gtt, idle_gtt, junction):
    if not (0 <= vram <= vram_total and 0 <= gtt <= gtt_total
            and 0 <= idle_gtt <= gtt_total and 0 < junction <= 150000):
        raise RuntimeError('invalid GPU telemetry')
    if vram_total - vram < VRAM_RESERVE:
        raise RuntimeError('VRAM guard: less than 512 MiB free')
    if junction >= JUNCTION_LIMIT:
        raise RuntimeError('temperature guard: junction reached 101 C')
    if gtt_total - gtt < GTT_RESERVE:
        raise RuntimeError('device-wide GTT guard: less than 2 GiB free')
    if gtt - idle_gtt > GTT_GROWTH_LIMIT:
        raise RuntimeError('device-wide GTT guard: more than 2 GiB above idle')

def selftest():
    import tempfile
    vtotal=17095983104
    gtotal=16414040064
    # Replay the exact idle and terminal readings from the stopped warm-up.
    guard(vtotal, 8793042944, gtotal, 326594560, 61706240, 40000)
    for args, expected in (
        ((vtotal,vtotal-511*MIB,gtotal,0,0,40000),'VRAM guard'),
        ((vtotal,0,gtotal,0,0,101000),'temperature guard'),
        ((vtotal,0,gtotal,gtotal-MIB,gtotal-2*MIB,40000),'less than 2 GiB'),
        ((vtotal,0,gtotal,2*1024*MIB+1,0,40000),'more than 2 GiB'),
        ((vtotal,0,gtotal,-1,0,40000),'invalid GPU telemetry'),
    ):
        try:
            guard(*args)
        except RuntimeError as exc:
            assert expected in str(exc), str(exc)
        else:
            raise AssertionError(expected)
    assert size('0') == 0 and size('13 kB') is None
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        header='drm-driver: amdgpu\ndrm-pdev: 0000:03:00.0\ndrm-client-id: '
        (p/'12').write_text(header+'4\ndrm-resident-gtt: 256 MiB\ndrm-memory-gtt: 999 MiB\n')
        (p/'13').write_text(header+'4\ndrm-memory-vram: 65536 KiB\ndrm-resident-gtt: 256 MiB\n')
        (p/'14').write_text(header+'5\ndrm-memory-gtt: 0 KiB\ndrm-resident-cpu: 12\n')
        (p/'15').write_text(header.replace('03:00.0','0e:00.0')+'6\ndrm-memory-gtt: 900 MiB\n')
        (p/'16').write_text('drm-driver: amdgpu\ndrm-memory-gtt: 999 MiB\n')
        assert drm_clients(p,'0000:03:00.0')=={4:{'gtt':256*MIB,'vram':64*MIB},5:{'gtt':0,'cpu':12}}
        assert drm_clients(p,'0000:01:00.0') is None
        assert drm_clients(p/'missing','0000:03:00.0') is None
