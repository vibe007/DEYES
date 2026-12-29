"""DEYES demo scene: simple procedural shapes with deterministic motion, no external assets.

    blender -b -P make_scene.py -- --out scene.blend [--frames 72] [--res 960x540]

Frames 0..71 at 24 fps (3 s), 960x540, Cycles. Everything is keyframed on EVERY frame from closed-form trajectories
(frames -2..frames+1, so the Vector pass at the first/last frame sees real neighbours) or driven by constraints, so the
animation is deterministic and independent of interpolation settings at integer frames.

Content
  ground      400 m plane, procedural checker x noise tiles, roughness 0.3 (glossy reflections, contact shadows)
  backdrop    two static blocks + a static ramp (occluders / disocclusions as the camera moves)
  pedestal    static cylinder (noise-marbled), with a mirror-chrome torus tumbling on top
  glass ball  clear glass (IOR 1.45) orbiting the pedestal and rolling; shadow rays pass through it (tinted, caustic-free)
  gold ball   rough gold metal, bouncing along x (|sin| hops) and spinning
  cube        checker-textured, tumbling about all three axes on a bobbing circle
  cylinder    voronoi-cell glossy plastic, spinning about its axis while sliding
  carousel    five small noise-coloured plastic cubes/icospheres orbiting above the pedestal
  neon ring   emissive torus (cyan), rotating, brightness pulsing
  lights      Nishita sky (sun disc on), warm area light (2 x 1 m), a magenta point light orbiting the scene
  camera      35 mm, arcs ~50 deg around the scene while lowering and dollying in; Track To an animated target empty
Every mesh has a unique pass_index (1..N, 0 = world) for the IndexOB pass; render.py writes their matrices.
Render-side settings (samples, seeds, passes, denoisers) live in render.py. Caustics and filter-glossy are off; no
volumes, no motion blur. Two Noisebase-style AOVs are added for the DEYES converter (compare.py): nb_logdepth
(log(1+1/d), sample-mean) and nb_albedo (first-hit base colour).
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--frames', type=int, default=72)
ap.add_argument('--res', default='960x540')
A = ap.parse_args(argv)
NF = A.frames
FPS = 24
KEY_FRAMES = range(-2, NF + 2)


# ------------------------------------------------------------------ scene / render defaults
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, NF - 1
    sc.render.fps = FPS
    w, h = map(int, A.res.split('x'))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.engine = 'CYCLES'
    c = sc.cycles
    c.max_bounces = 8
    c.diffuse_bounces = 3
    c.glossy_bounces = 4
    c.transmission_bounces = 8
    c.volume_bounces = 0
    c.transparent_max_bounces = 8
    c.caustics_reflective = False      # caustic-free: everything converges at the 4096-spp GT
    c.caustics_refractive = False
    c.blur_glossy = 0.0                # filter glossy off
    sc.render.use_motion_blur = False
    sc.view_settings.view_transform = 'AgX'
    return sc


# ------------------------------------------------------------------ materials
def _mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes['Principled BSDF']


def principled(name, color, rough=0.5, metal=0.0, coat=0.0):
    m, nt, b = _mat(name)
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    b.inputs['Coat Weight'].default_value = coat
    return m


def _texcoord(nt, kind='Object'):
    tc = nt.nodes.new('ShaderNodeTexCoord')
    return tc.outputs[kind]


def checker_mat(name, c1, c2, scale, rough=0.4, coord='Object'):
    m, nt, b = _mat(name)
    ck = nt.nodes.new('ShaderNodeTexChecker')
    ck.inputs['Color1'].default_value = (*c1, 1)
    ck.inputs['Color2'].default_value = (*c2, 1)
    ck.inputs['Scale'].default_value = scale
    nt.links.new(_texcoord(nt, coord), ck.inputs['Vector'])
    nt.links.new(ck.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    return m


def ground_mat():
    """Checker tiles modulated by a fine noise (dirt) that also varies roughness 0.2-0.45."""
    m, nt, b = _mat('ground')
    co = _texcoord(nt, 'Object')
    ck = nt.nodes.new('ShaderNodeTexChecker')
    ck.inputs['Color1'].default_value = (0.62, 0.60, 0.56, 1)
    ck.inputs['Color2'].default_value = (0.16, 0.17, 0.19, 1)
    ck.inputs['Scale'].default_value = 1.0            # object coords in metres -> 1 m tiles
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 2.5
    nz.inputs['Detail'].default_value = 6.0
    nt.links.new(co, ck.inputs['Vector'])
    nt.links.new(co, nz.inputs['Vector'])
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 0.35
    nt.links.new(ck.outputs['Color'], mix.inputs['A'])
    nt.links.new(nz.outputs['Color'], mix.inputs['B'])
    nt.links.new(mix.outputs['Result'], b.inputs['Base Color'])
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.inputs['To Min'].default_value = 0.2
    mr.inputs['To Max'].default_value = 0.45
    nt.links.new(nz.outputs['Fac'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], b.inputs['Roughness'])
    return m


def noise_mat(name, c1, c2, scale, rough=0.35, metal=0.0, detail=4.0):
    """Marbled / blotchy colour from a noise texture through a 2-stop colour ramp."""
    m, nt, b = _mat(name)
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = detail
    nz.inputs['Distortion'].default_value = 1.5
    nt.links.new(_texcoord(nt), nz.inputs['Vector'])
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].position = 0.35
    cr.color_ramp.elements[0].color = (*c1, 1)
    cr.color_ramp.elements[1].position = 0.65
    cr.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(nz.outputs['Fac'], cr.inputs['Fac'])
    nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m


def voronoi_mat(name, cell, edge, scale, rough=0.15):
    """Voronoi cells with dark borders, glossy plastic (coat)."""
    m, nt, b = _mat(name)
    vo = nt.nodes.new('ShaderNodeTexVoronoi')
    vo.feature = 'DISTANCE_TO_EDGE'
    vo.inputs['Scale'].default_value = scale
    nt.links.new(_texcoord(nt), vo.inputs['Vector'])
    vc = nt.nodes.new('ShaderNodeTexVoronoi')            # per-cell colour jitter
    vc.inputs['Scale'].default_value = scale
    nt.links.new(_texcoord(nt), vc.inputs['Vector'])
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = (*edge, 1)
    cr.color_ramp.elements[1].position = 0.06
    cr.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(vo.outputs['Distance'], cr.inputs['Fac'])
    tint = nt.nodes.new('ShaderNodeMix')
    tint.data_type = 'RGBA'
    tint.blend_type = 'MIX'
    tint.inputs['Factor'].default_value = 0.25
    tint.inputs['A'].default_value = (*cell, 1)
    nt.links.new(vc.outputs['Color'], tint.inputs['B'])
    mul = nt.nodes.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    nt.links.new(tint.outputs['Result'], mul.inputs['A'])
    nt.links.new(cr.outputs['Color'], mul.inputs['B'])
    nt.links.new(mul.outputs['Result'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    b.inputs['Coat Weight'].default_value = 0.6
    return m


def glass_mat(name, ior=1.45, tint=(0.95, 0.98, 1.0)):
    """Clear glass. Shadow rays see a tinted Transparent BSDF instead, so the glass casts a light, caustic-free
    shadow that next-event estimation can resolve (no refractive-caustic paths needed)."""
    m, nt, b = _mat(name)
    b.inputs['Base Color'].default_value = (*tint, 1)
    b.inputs['Roughness'].default_value = 0.0
    b.inputs['Transmission Weight'].default_value = 1.0
    b.inputs['IOR'].default_value = ior
    out = nt.nodes['Material Output']
    lp = nt.nodes.new('ShaderNodeLightPath')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    tr.inputs['Color'].default_value = (0.75, 0.80, 0.85, 1)
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Shadow Ray'], mx.inputs['Fac'])
    nt.links.new(b.outputs['BSDF'], mx.inputs[1])
    nt.links.new(tr.outputs['BSDF'], mx.inputs[2])
    nt.links.new(mx.outputs['Shader'], out.inputs['Surface'])
    return m


def emission_mat(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*color, 1)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return m, em


# ------------------------------------------------------------------ objects
def add(prim, name, mat, smooth=True, **kw):
    getattr(bpy.ops.mesh, f'primitive_{prim}_add')(**kw)
    ob = bpy.context.object
    ob.name = name
    ob.data.materials.append(mat)
    if smooth:
        for p in ob.data.polygons:
            p.use_smooth = True
    return ob


def bevel(ob, width=0.03, segments=3):
    md = ob.modifiers.new('bevel', 'BEVEL')
    md.width = width
    md.segments = segments
    md.limit_method = 'ANGLE'
    md.harden_normals = True
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))      # smooth bevels, flat faces
    return ob


def animate(ob, fn):
    """fn(frame) -> dict(location=..., rotation_euler=..., scale=...); keyed on every frame in KEY_FRAMES."""
    for f in KEY_FRAMES:
        for path, v in fn(f).items():
            setattr(ob, path, v)
            ob.keyframe_insert(path, frame=f)


def t_of(f):
    return f / FPS                     # seconds


# ------------------------------------------------------------------ world
def world_sky():
    sc = bpy.context.scene
    w = bpy.data.worlds.new('sky')
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes['Background']
    sky = nt.nodes.new('ShaderNodeTexSky')
    old = hasattr(sky, 'dust_density')      # Blender 4.5; 5.x renamed both
    sky.sky_type = 'NISHITA' if old else 'SINGLE_SCATTERING'
    sky.sun_disc = True
    sky.sun_size = math.radians(2.0)
    sky.sun_intensity = 0.8
    sky.sun_elevation = math.radians(28.0)
    sky.sun_rotation = math.radians(215.0)
    sky.altitude = 0.0
    sky.air_density = 1.0
    setattr(sky, 'dust_density' if old else 'aerosol_density', 0.4)
    sky.ozone_density = 1.0
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 0.08
    return w


# ------------------------------------------------------------------ build
def build():
    sc = reset()
    world_sky()

    # static set
    add('plane', 'ground', ground_mat(), smooth=False, size=400.0, location=(0, 0, 0))
    blk = principled('block_paint', (0.55, 0.25, 0.12), rough=0.6)
    b1 = add('cube', 'block_L', blk, smooth=False, size=1.0, location=(-4.2, 4.0, 1.2))
    b1.scale = (1.6, 1.0, 2.4)
    b1.rotation_euler = (0, 0, math.radians(18))
    bevel(b1)
    b2 = add('cube', 'block_R', principled('block_blue', (0.12, 0.22, 0.45), rough=0.45), smooth=False,
             size=1.0, location=(3.8, 4.6, 0.9))
    b2.scale = (2.2, 1.0, 1.8)
    b2.rotation_euler = (0, 0, math.radians(-12))
    bevel(b2)
    ramp = add('cube', 'ramp', noise_mat('concrete', (0.35, 0.35, 0.33), (0.6, 0.58, 0.55), 6.0, rough=0.8),
               smooth=False, size=1.0, location=(4.6, 0.6, 0.25))
    ramp.scale = (1.2, 2.0, 0.5)
    bevel(ramp, 0.02)
    ped = add('cylinder', 'pedestal', noise_mat('marble', (0.85, 0.84, 0.80), (0.45, 0.44, 0.47), 2.5, rough=0.25),
              vertices=96, radius=0.9, depth=0.5, location=(0, 0, 0.25))
    bevel(ped, 0.03)

    # chrome torus tumbling on the pedestal
    chrome = principled('chrome', (0.92, 0.92, 0.94), rough=0.06, metal=1.0)
    tor = add('torus', 'chrome_torus', chrome, major_radius=0.45, minor_radius=0.14, major_segments=96,
              minor_segments=32, location=(0, 0, 1.15))
    animate(tor, lambda f: {'rotation_euler': Euler((math.radians(70) + 0.9 * t_of(f), 0.0, 1.6 * t_of(f)))})

    # glass ball orbiting the pedestal (and rolling)
    gb = add('uv_sphere', 'glass_ball', glass_mat('glass'), segments=96, ring_count=48, radius=0.55)

    def glass_path(f):
        a = math.radians(200) + 2 * math.pi * t_of(f) / 6.0              # 60 deg/s
        R = 2.5
        return {'location': Vector((R * math.cos(a), R * math.sin(a), 0.55)),
                'rotation_euler': Euler((0.0, 0.0, a))}
    animate(gb, glass_path)

    # gold ball bouncing along x
    gold = principled('gold', (1.0, 0.71, 0.29), rough=0.22, metal=1.0)
    gd = add('uv_sphere', 'gold_ball', gold, segments=64, ring_count=32, radius=0.4)

    def bounce(f):
        t = t_of(f)
        x = -3.4 + 1.0 * t
        z = 0.4 + 1.3 * abs(math.sin(math.pi * t / 1.1))                 # hop period 1.1 s
        return {'location': Vector((x, 1.4, z)), 'rotation_euler': Euler((0.0, 2.5 * t, 0.7 * t))}
    animate(gd, bounce)

    # checker cube tumbling on a bobbing circle
    cube = add('cube', 'checker_cube', checker_mat('checker', (0.9, 0.85, 0.2), (0.08, 0.08, 0.1), 3.0, rough=0.35),
               smooth=False, size=0.7)
    bevel(cube, 0.04)

    def tumble(f):
        t = t_of(f)
        a = 1.3 * t
        return {'location': Vector((2.2 + 0.6 * math.cos(a), 1.6 + 0.6 * math.sin(a), 1.1 + 0.25 * math.sin(3.1 * t))),
                'rotation_euler': Euler((1.7 * t, 1.1 * t, 0.6 * t))}
    animate(cube, tumble)

    # voronoi cylinder spinning + sliding
    cyl = add('cylinder', 'voronoi_cylinder', voronoi_mat('voronoi', (0.15, 0.55, 0.30), (0.02, 0.03, 0.02), 5.0),
              vertices=96, radius=0.38, depth=1.1)
    bevel(cyl, 0.02)

    def spin(f):
        t = t_of(f)
        return {'location': Vector((1.9 - 0.35 * t, -1.6, 0.55)), 'rotation_euler': Euler((0.0, 0.0, 2.2 * t))}
    animate(cyl, spin)

    # carousel of small plastic shapes above the pedestal
    cols = [((0.8, 0.1, 0.1), (0.95, 0.6, 0.1)), ((0.1, 0.3, 0.8), (0.6, 0.8, 0.95)),
            ((0.9, 0.9, 0.9), (0.3, 0.3, 0.35)), ((0.5, 0.1, 0.6), (0.95, 0.4, 0.7)),
            ((0.1, 0.5, 0.45), (0.8, 0.9, 0.4))]
    for i, (c1, c2) in enumerate(cols):
        mat = noise_mat(f'plastic{i}', c1, c2, 4.0 + i, rough=0.3)
        if i % 2 == 0:
            ob = add('cube', f'carousel{i}', mat, smooth=False, size=0.26)
            bevel(ob, 0.02, 2)
        else:
            ob = add('ico_sphere', f'carousel{i}', mat, smooth=False, subdivisions=1, radius=0.17)

        def orbit(f, i=i):
            t = t_of(f)
            a = 2 * math.pi * i / 5 - 1.4 * t
            return {'location': Vector((1.35 * math.cos(a), 1.35 * math.sin(a), 1.75 + 0.15 * math.sin(2 * t + i))),
                    'rotation_euler': Euler((2.0 * t + i, 1.3 * t, 0.0))}
        animate(ob, orbit)

    # neon ring: emissive torus, rotating, pulsing
    neon, em = emission_mat('neon', (0.02, 0.55, 1.0), 14.0)
    ring = add('torus', 'neon_ring', neon, major_radius=0.42, minor_radius=0.04, major_segments=96, minor_segments=16)
    animate(ring, lambda f: {'location': Vector((-1.9, -1.5, 1.25 + 0.1 * math.sin(2.0 * t_of(f)))),
                             'rotation_euler': Euler((math.radians(75), 0.0, 1.2 * t_of(f)))})
    for f in KEY_FRAMES:
        em.inputs['Strength'].default_value = 14.0 + 6.0 * math.sin(2 * math.pi * t_of(f) / 1.5)
        em.inputs['Strength'].keyframe_insert('default_value', frame=f)

    # lights
    ad = bpy.data.lights.new('key_area', 'AREA')
    ad.shape = 'RECTANGLE'
    ad.size, ad.size_y = 2.0, 1.0
    ad.energy = 450.0
    ad.color = (1.0, 0.88, 0.75)
    al = bpy.data.objects.new('key_area', ad)
    sc.collection.objects.link(al)
    al.location = (-3.0, -3.0, 4.2)
    al.rotation_euler = (Vector((0, 0, 0.6)) - al.location).to_track_quat('-Z', 'Y').to_euler()

    pdat = bpy.data.lights.new('orbit_point', 'POINT')
    pdat.energy = 120.0
    pdat.color = (1.0, 0.35, 0.8)
    pdat.shadow_soft_size = 0.08
    pl = bpy.data.objects.new('orbit_point', pdat)
    sc.collection.objects.link(pl)
    animate(pl, lambda f: {'location': Vector((3.2 * math.cos(0.9 * t_of(f) + 0.5), 3.2 * math.sin(0.9 * t_of(f) + 0.5),
                                               2.2))})

    # camera: arc + dolly + descend, tracking an animated target
    cd = bpy.data.cameras.new('cam')
    cd.lens = 35.0
    cd.sensor_width = 36.0
    cd.sensor_fit = 'AUTO'
    cd.clip_start = 0.05
    cd.clip_end = 500.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = bpy.data.objects.new('cam_target', None)
    sc.collection.objects.link(tgt)
    con = cam.constraints.new('TRACK_TO')
    con.target = tgt
    con.track_axis = 'TRACK_NEGATIVE_Z'
    con.up_axis = 'UP_Y'

    def cam_path(f):
        u = f / (NF - 1)
        s = 0.5 - 0.5 * math.cos(math.pi * u)                            # ease in/out
        a = math.radians(-118 + 50 * s)
        R = 9.0 - 1.6 * s
        return {'location': Vector((R * math.cos(a), R * math.sin(a), 3.4 - 1.1 * s))}
    animate(cam, cam_path)
    animate(tgt, lambda f: {'location': Vector((0.2 * math.sin(math.pi * f / (NF - 1)), 0.4, 0.8))})

    n = nb_aovs(sc)
    # unique Object Index per mesh (1..N by name; 0 = world). All motion is rigid object transforms (no shape keys,
    # armatures, deform modifiers or simulations), so prev_world_pos = M_prev @ inv(M_cur) @ P is exact per object.
    for i, ob in enumerate(sorted((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: o.name)):
        ob.pass_index = i + 1
    print(f'scene built: {len(bpy.data.objects)} objects, AOVs on {n} materials')
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=A.out, relative_remap=False)


# ------------------------------------------------------------------ Noisebase-style AOVs
def _albedo_source(nt):
    for t in ['BSDF_PRINCIPLED', 'BSDF_DIFFUSE', 'BSDF_GLASS', 'BSDF_GLOSSY']:
        for n in nt.nodes:
            if n.type == t:
                s = n.inputs.get('Base Color' if t == 'BSDF_PRINCIPLED' else 'Color')
                if s is None:
                    continue
                if s.is_linked:
                    return s.links[0].from_socket, None
                return None, tuple(s.default_value)[:3]
    return None, (0.0, 0.0, 0.0)                                         # emitters -> albedo 0 (Noisebase)


def nb_aovs(sc):
    vl = sc.view_layers[0]
    for name, typ in (('nb_logdepth', 'VALUE'), ('nb_albedo', 'COLOR')):
        if name not in [a.name for a in vl.aovs]:
            a = vl.aovs.add()
            a.name, a.type = name, typ
    n = 0
    for m in bpy.data.materials:
        if not (m.use_nodes and m.node_tree):
            continue
        nt = m.node_tree
        # nb_logdepth = log(1 + 1/view distance)
        cd = nt.nodes.new('ShaderNodeCameraData')
        inv = nt.nodes.new('ShaderNodeMath')
        inv.operation = 'DIVIDE'
        inv.inputs[0].default_value = 1.0
        nt.links.new(cd.outputs['View Distance'], inv.inputs[1])
        add1 = nt.nodes.new('ShaderNodeMath')
        add1.operation = 'ADD'
        add1.inputs[1].default_value = 1.0
        nt.links.new(inv.outputs['Value'], add1.inputs[0])
        lg = nt.nodes.new('ShaderNodeMath')
        lg.operation = 'LOGARITHM'
        lg.inputs[1].default_value = math.e
        nt.links.new(add1.outputs['Value'], lg.inputs[0])
        ao = nt.nodes.new('ShaderNodeOutputAOV')
        ao.aov_name = 'nb_logdepth'
        nt.links.new(lg.outputs['Value'], ao.inputs['Value'])
        # nb_albedo = first-hit base colour
        sock, const = _albedo_source(nt)
        aa = nt.nodes.new('ShaderNodeOutputAOV')
        aa.aov_name = 'nb_albedo'
        if sock is not None:
            nt.links.new(sock, aa.inputs['Color'])
        else:
            aa.inputs['Color'].default_value = (*const, 1.0)
        n += 1
    return n


build()
