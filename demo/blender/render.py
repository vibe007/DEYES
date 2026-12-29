"""Render the demo scene with every pass DEYES needs, and denoise it with OIDN and OptiX (Blender 4.5 or 5.2 LTS, one visible OptiX GPU).
On a Mac: renders with Metal, without OptiX.  Without such a GPU: renders on the CPU.

    blender -b renders/scene.blend -P demo/blender/render.py -- --out renders --spps 1 4 16 --ref-spp 4096 [--frames 0-7]

Writes, per sample count N:
  spp{N}/frame_####.exr   all passes (32 bit): `Noisy Image`, normal, motion, position, object index, denoising albedo, log-depth
  spp{N}/oidn_####.exr    OIDN (compositor): HDR, prefilter `Accurate` = albedo and normal are denoised on their own first, then the image
                          with these clean guides
  spp{N}/optix_####.exr   OptiX (render time), albedo + normal guides
and ref/frame_####.exr (--ref-spp samples, another seed) and scene.json (camera and object matrices).  Existing frames are skipped."""
import argparse
import json
import os
import sys

import bpy

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--spps', type=int, nargs='*', default=[1, 4, 16])
ap.add_argument('--ref-spp', type=int, default=0, help='also render the reference (0: no)')
ap.add_argument('--frames', default='', help='first-last (default: all)')
A = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
A.out = os.path.abspath(A.out)
prefs = bpy.context.preferences.addons['cycles'].preferences
DEVICE = 'CPU'
for kind in ('OPTIX', 'METAL'):                     # the first kind of GPU found, else the CPU
    try:
        prefs.compute_device_type = kind
    except TypeError:                               # not in this Blender
        continue
    prefs.get_devices()
    if any(d.type == kind for d in prefs.devices):
        DEVICE = kind
        break
print('Cycles device:', DEVICE)
sc, layer = bpy.context.scene, bpy.context.view_layer
frames = range(sc.frame_start, sc.frame_end + 1)
if A.frames:
    a, b = map(int, A.frames.split('-'))
    frames = range(a, b + 1)


def setup():
    if DEVICE != 'CPU':
        for d in prefs.devices:
            d.use = d.type == DEVICE
        assert sum(d.use for d in prefs.devices) == 1, f'needs exactly one {DEVICE} device (OptiX: set CUDA_VISIBLE_DEVICES)'
    sc.cycles.device = 'CPU' if DEVICE == 'CPU' else 'GPU'
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_animated_seed = True              # new noise in every frame
    sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.filter_width = 1.0                    # Blackman-Harris, 1 px: DEYES is trained on narrow pixel filters
    sc.cycles.denoiser = 'OPTIX' if DEVICE == 'OPTIX' else 'OPENIMAGEDENOISE'
    sc.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    sc.cycles.denoising_use_gpu = DEVICE != 'CPU'
    sc.render.use_persistent_data = False           # True makes the reference, which has fewer passes, too bright
    s = sc.render.image_settings
    if hasattr(s, 'media_type'):                    # Blender 5.x
        s.media_type = 'MULTI_LAYER_IMAGE'
    s.file_format, s.color_depth, s.exr_codec, s.color_mode = 'OPEN_EXR_MULTILAYER', '32', 'ZIP', 'RGB'


def compositor(folder):
    """`Noisy Image` -> OIDN -> folder/oidn_####.exr, render-time OptiX result -> folder/optix_####.exr."""
    old = hasattr(sc, 'node_tree')                  # Blender 4.5; 5.x has another compositor API
    if old:
        sc.use_nodes = True
        nt = sc.node_tree
        nt.nodes.clear()
    else:
        nt = sc.compositing_node_group = bpy.data.node_groups.new('compositor', 'CompositorNodeTree')
    rl = nt.nodes.new('CompositorNodeRLayers')
    oidn = nt.nodes.new('CompositorNodeDenoise')
    if old:
        oidn.use_hdr, oidn.prefilter, oidn.quality = True, 'ACCURATE', 'HIGH'
    else:
        for k, v in (('HDR', True), ('Prefilter', 'Accurate'), ('Quality', 'High')):
            oidn.inputs[k].default_value = v
    for a, b in (('Noisy Image', 'Image'), ('Denoising Normal', 'Normal'), ('Denoising Albedo', 'Albedo')):
        nt.links.new(rl.outputs[a], oidn.inputs[b])
    for name, image in (('oidn', oidn.outputs['Image']), ('optix', rl.outputs['Image'])):
        if name == 'optix' and DEVICE != 'OPTIX':
            continue
        out = nt.nodes.new('CompositorNodeOutputFile')
        if not old:
            out.format.media_type = 'IMAGE'
        out.format.file_format, out.format.color_depth, out.format.exr_codec, out.format.color_mode = 'OPEN_EXR', '32', 'ZIP', 'RGB'
        if old:
            out.base_path, out.file_slots[0].path = folder, name + '_'
        else:
            out.directory, out.file_name = folder, name + '_####'
            out.file_output_items.new('RGBA', '')
        nt.links.new(image, out.inputs[0])


def passes(on):
    layer.use_pass_z = layer.use_pass_normal = layer.use_pass_vector = layer.use_pass_position = layer.use_pass_object_index = on
    layer.cycles.denoising_store_passes = layer.cycles.use_denoising = sc.cycles.use_denoising = sc.render.use_compositing = on


def render(folder, spp, seed):
    sc.cycles.samples, sc.cycles.seed = spp, seed
    for f in frames:
        sc.render.filepath = os.path.join(folder, f'frame_{f:04d}.exr')
        if not os.path.exists(sc.render.filepath):
            sc.frame_set(f)
            bpy.ops.render.render(write_still=True)


def matrices():
    """scene.json: camera-to-world and projection matrices, and object-to-world matrices by object index, for every frame."""
    w, h = sc.render.resolution_x, sc.render.resolution_y
    rec = {}
    for f in range(sc.frame_start - 1, sc.frame_end + 1):
        sc.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        cam = sc.camera.evaluated_get(deps)
        rec[f] = {'camera': [list(r) for r in cam.matrix_world],
                  'projection': [list(r) for r in cam.calc_matrix_camera(deps, x=w, y=h)],
                  'objects': {o.pass_index: [list(r) for r in o.evaluated_get(deps).matrix_world] for o in sc.objects if o.type == 'MESH'}}
    with open(os.path.join(A.out, 'scene.json'), 'w') as fp:
        json.dump(rec, fp)


os.makedirs(A.out, exist_ok=True)
setup()
matrices()
passes(True)
for spp in A.spps:
    folder = os.path.join(A.out, f'spp{spp}')
    compositor(folder)
    render(folder, spp, seed=0)
if A.ref_spp:
    passes(False)
    while len(layer.aovs):
        layer.aovs.remove(layer.aovs[0])
    render(os.path.join(A.out, 'ref'), A.ref_spp, seed=3003)
