"""Convert one official MOVi-A shard into a ten-scene engineering smoke set.

This is not the proposed 512-scene pilot or the held-out evaluation set.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

import crc32c
import numpy as np
from PIL import Image, ImageDraw
import torch
from tfrecord import example_pb2
from scipy.spatial.transform import Rotation

from domino.compat import load_vae
from domino.data import sha256, write_json
from .data import OFFSET


def records(path):
    def crc(raw):
        value = crc32c.crc32c(raw)
        return (((value >> 15) | (value << 17)) + 0xa282ead8) & 0xffffffff
    with Path(path).open('rb') as f:
        while True:
            length = f.read(8)
            if not length:
                return
            if len(length) != 8 or struct.unpack('<I', f.read(4))[0] != crc(length):
                raise ValueError('Invalid TFRecord length CRC')
            raw = f.read(struct.unpack('<Q', length)[0])
            if struct.unpack('<I', f.read(4))[0] != crc(raw):
                raise ValueError('Invalid TFRecord data CRC')
            example = example_pb2.Example()
            example.ParseFromString(raw)
            result = {}
            for key, feature in example.features.feature.items():
                kind = feature.WhichOneof('kind')
                result[key] = list(getattr(feature, kind).value)
            yield result


def prepare(root):
    root = Path(root)
    shard = root/'source/train-00000.tfrecord'
    raw = list(records(shard))
    raw.sort(key=lambda r: hashlib.sha256(b'42:'+r['metadata/video_name'][0]).hexdigest())
    rows, audit = [], []
    for index, r in enumerate(raw[:10]):
        scene = r['metadata/video_name'][0].decode()
        if not scene.isdigit() or r['metadata/num_frames'] != [24] or r['metadata/width'] != [128]:
            raise ValueError('Unexpected MOVi metadata')
        n = r['metadata/num_instances'][0]
        if not 3 <= n <= 10:
            raise ValueError('Unexpected object count')
        start = int(hashlib.sha256(('42:window:'+scene).encode()).hexdigest()[:8], 16) % 20
        frames = list(range(start, start+5))
        path = root/'scenes'/scene
        path.mkdir(parents=True, exist_ok=True)
        images, tokens, hashes = [], [], []
        for frame in frames:
            destination = path/f'{frame:02d}.png'
            destination.write_bytes(r['video'][frame])
            with Image.open(destination) as im:
                if im.size != (128, 128) or im.mode != 'RGB':
                    raise ValueError('Wrong image size/mode')
            images.append(str(destination.relative_to(root)))
            tokens.append(str(destination.with_suffix('.pt').relative_to(root)))
            hashes.append(sha256(destination))
            (path/f'{frame:02d}_mask.png').write_bytes(r['segmentations'][frame])
        positions = np.asarray(r['instances/positions'], np.float32).reshape(n, 24, 3)
        camera = np.asarray(r['camera/positions']).reshape(24, 3)
        quaternion = np.asarray(r['camera/quaternions']).reshape(24, 4)
        image_positions = np.asarray(r['instances/image_positions']).reshape(n, 24, 2)
        focal = r['camera/focal_length'][0]/r['camera/sensor_width'][0]
        projection_errors = []
        for f in frames:
            local = Rotation.from_quat(quaternion[f, [1, 2, 3, 0]]).inv().apply(positions[:, f]-camera[f])
            projected = np.stack((.5+local[:, 0]/-local[:, 2]*focal,
                                  .5-local[:, 1]/-local[:, 2]*focal), -1)
            projection_errors.append(float(np.abs(projected-image_positions[:, f]).max()))
            if projection_errors[-1] > 1e-5:
                raise ValueError('World-state / camera / image-coordinate alignment failed')
            if f == frames[2]:
                with Image.open(path/f'{f:02d}.png') as im:
                    overlay = im.convert('RGB').resize((512, 512))
                draw = ImageDraw.Draw(overlay)
                for object_id, (x, y) in enumerate(projected*512):
                    draw.ellipse((x-3, y-3, x+3, y+3), outline='white', width=2)
                    draw.text((x+4, y), str(object_id), fill='white')
                overlay.save(path/'state_alignment.png')
        velocity = np.asarray(r['instances/velocities'], np.float32).reshape(n, 24, 3)
        bbox = np.asarray(r['instances/bboxes_3d'], np.float32).reshape(n, 24, 8, 3)
        visibility = np.asarray(r['instances/visibility']).reshape(n, 24)
        collision_frames = np.asarray(r['events/collisions/frame'])
        pairs = np.asarray(r['events/collisions/instances']).reshape(-1, 2)
        no_contact = np.ones((n, 2), dtype=bool)
        for t in range(2):
            a, b = frames[2+t], frames[3+t]
            # Conservatively exclude both boundary frames (event frames are quantized).
            touched = pairs[(collision_frames >= a) & (collision_frames <= b)].ravel()
            no_contact[touched[touched < n], t] = False
        accel = np.diff(velocity[:, frames[2:]], axis=1)*12
        g_error = np.linalg.norm(accel-np.array([0, 0, -10.]), axis=-1)
        above_floor = bbox[:, frames[2:]][..., 2].min(-1) > .05
        freeflight = no_contact & above_floor[:, :-1] & above_floor[:, 1:] & (g_error < .5)
        states = np.concatenate((positions[:, frames], velocity[:, frames]), -1)
        # Eligibility depends on history only, never future visibility.
        history_visible = (visibility[:, frames[:3]] > 0).any(1)
        if not history_visible.any():
            raise ValueError('History has no visible object')
        np.savez(path/'supervision.npz', states=states, history_visible=history_visible,
                 no_contact=no_contact, freeflight=freeflight)
        # Keep original fields needed to audit conversion; not used in model inputs.
        write_json(path/'annotation_reference.json', {
            k: r[k] for k in ('camera/positions', 'camera/quaternions', 'camera/focal_length',
                             'camera/sensor_width', 'instances/image_positions',
                             'events/collisions/frame', 'events/collisions/instances')})
        kin = np.diff(positions[:, frames[2:]], axis=1)*12 - (velocity[:, frames[2:-1]]+velocity[:, frames[3:]])/2
        audit.append(dict(scene_id=scene, frames=frames, objects=n,
                          projection_max_error=max(projection_errors),
                          visible_history=int(history_visible.sum()),
                          no_contact_intervals=int(no_contact.sum()), freeflight_intervals=int(freeflight.sum()),
                          freeflight_acceleration_error_max=float(g_error[freeflight].max()) if freeflight.any() else None,
                          no_contact_kinematic_error_mean=float(np.linalg.norm(kin, axis=-1)[no_contact].mean()) if no_contact.any() else None))
        rows.append(dict(scene_id=scene, split='train' if index < 8 else 'val',
                         official_split='train', frames=frames, timestamps=[f/12 for f in frames],
                         history_rgb=images[:3], target_rgb=images[3:], history_vq=tokens[:3], target_vq=tokens[3:],
                         rgb_sha256=hashes, supervision=str((path/'supervision.npz').relative_to(root))))
    if sum(x['freeflight_intervals'] for x in audit[:8]) == 0:
        raise ValueError('No free-flight supervision in this fixed smoke set')
    content = ''.join(json.dumps(r)+'\n' for r in rows)
    manifest = root/'manifest.jsonl'
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError('Refusing to change an existing manifest')
    manifest.write_text(content)
    write_json(root/'data_audit.json', dict(purpose='engineering smoke only; 8 train + 2 tuning-val scenes',
        source='https://storage.googleapis.com/kubric-public/tfds/movi_a/128x128/1.0.0/movi_a-train.tfrecord-00000-of-00512',
        shard_sha256=sha256(shard), manifest_sha256=sha256(manifest), fps=12, scenes=audit,
        gravity_gate='No contact on both interval endpoints, bbox above floor, GT acceleration within 0.5 m/s^2 of gravity; loss-only applicability',
        gravity_m_s2=[0, 0, -10.],
        gravity_source='https://github.com/google-research/kubric/blob/main/kubric/core/scene.py',
        test_data_used=False, tfrecord_crc_verified=True))
    return rows


def encode(root, rows, vae_path, device):
    root = Path(root)
    vae = load_vae(vae_path, device)
    panels, errors = [], []
    with torch.inference_mode():
        for row in rows:
            for i, (rgb, cache) in enumerate(zip(row['history_rgb']+row['target_rgb'], row['history_vq']+row['target_vq'])):
                with Image.open(root/rgb) as im:
                    original = im.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
                codes = vae.encode([original])[0].cpu().long()
                if codes.shape != (1024,) or codes.min() < 0 or codes.max() >= 8192:
                    raise ValueError('VQ range mismatch')
                if (root/cache).exists():
                    if not torch.equal(torch.load(root/cache, weights_only=True), codes+OFFSET):
                        raise ValueError('Existing VQ cache differs')
                else:
                    torch.save(codes+OFFSET, root/cache)
                if i in (2, 4):
                    reconstructed = vae.decode(codes[None].to(device))[0]
                    reconstructed.save((root/rgb).with_name(f'{Path(rgb).stem}_reconstruction.png'))
                    mse = np.square(np.asarray(original, np.float32)-np.asarray(reconstructed, np.float32)).mean()
                    errors.append(dict(scene_id=row['scene_id'], frame=row['frames'][i], psnr=float(10*np.log10(255**2/max(mse, 1e-8)))))
                    panel = Image.new('RGB', (256, 150), 'white')
                    panel.paste(original.resize((128, 128)), (0, 22))
                    panel.paste(reconstructed.resize((128, 128)), (128, 22))
                    ImageDraw.Draw(panel).text((2, 4), f"{row['scene_id']} f{row['frames'][i]}: RGB | VQ", fill='black')
                    panels.append(panel)
            print(json.dumps(dict(event='encoded_scene', scene=row['scene_id'])), flush=True)
    sheet = Image.new('RGB', (1024, 750), 'white')
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%4)*256, (i//4)*150))
    sheet.save(root/'vq_contact_sheet.png')
    write_json(root/'vq_audit.json', dict(encoded_images=len(rows)*5, reconstruction=errors,
        vae_config_sha256=sha256(Path(vae_path)/'vqgan.yaml'), vae_checkpoint_sha256=sha256(Path(vae_path)/'vqgan.ckpt'),
        preprocessing='RGB 128 -> 512 LANCZOS, no crop', manual_review_passed=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--vae-path')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    rows = prepare(a.root)
    if a.vae_path:
        encode(a.root, rows, a.vae_path, a.device)


if __name__ == '__main__':
    main()
