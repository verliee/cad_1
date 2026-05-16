# lesson_5_v1 enhanced face_graph with richer raw CAD topology/geometry
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone

from OCC.Extend.TopologyUtils import TopologyExplorer, WireExplorer

from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepGProp import brepgprop_SurfaceProperties, brepgprop_LinearProperties
from OCC.Core.GProp import GProp_GProps

from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_INTERNAL, TopAbs_EXTERNAL

from OCC.Core.Bnd import Bnd_Box
try:
    from OCC.Core.BRepBndLib import brepbndlib
except ImportError:
    brepbndlib = None

from OCC.Core.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_OffsetSurface,
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_Hyperbola,
    GeomAbs_Parabola,
    GeomAbs_BezierCurve,
    GeomAbs_BSplineCurve,
    GeomAbs_OffsetCurve,
)

try:
    from OCC.Core.BRepTools import breptools
except ImportError:
    breptools = None

try:
    from OCC.Core.BRepGProp import brepgprop
except ImportError:
    brepgprop = None

import json
import math
import os
from glob import glob


STEP_DIR = "data/step"
GRAPH_DIR = "data/graphs_v1"

FIXED_SURFACE_TYPE_VOCAB = {
    "Plane": 0,
    "Cylinder": 1,
    "Cone": 2,
    "Sphere": 3,
    "Torus": 4,
    "BezierSurface": 5,
    "BSplineSurface": 6,
    "SurfaceOfRevolution": 7,
    "SurfaceOfExtrusion": 8,
    "OffsetSurface": 9,
    "OtherSurface": 10,
}

FIXED_CURVE_TYPE_VOCAB = {
    "Line": 0,
    "Circle": 1,
    "Ellipse": 2,
    "Hyperbola": 3,
    "Parabola": 4,
    "BezierCurve": 5,
    "BSplineCurve": 6,
    "OffsetCurve": 7,
    "OtherCurve": 8,
}

BASIS_CURVE_TYPE_ORDER = [
    "Line",
    "Circle",
    "Ellipse",
    "Hyperbola",
    "Parabola",
    "BezierCurve",
    "BSplineCurve",
    "OffsetCurve",
    "OtherCurve",
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_step(path: str):
    reader = STEPControl_Reader()
    status = reader.ReadFile(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 读取失败: {path}")

    reader.TransferRoots()
    return reader.OneShape()


def collect_global_topology(shape):
    topo = TopologyExplorer(shape, ignore_orientation=True)
    solids = list(topo.solids())
    shells = list(topo.shells())
    faces = list(topo.faces())
    wires = list(topo.wires())
    edges = list(topo.edges())
    vertices = list(topo.vertices())
    return solids, shells, faces, wires, edges, vertices


def find_shape_id(target_shape, shape_list):
    for i, shp in enumerate(shape_list):
        if shp.IsSame(target_shape):
            return i
    return -1


def surface_type_to_str(surface_type):
    if surface_type == GeomAbs_Plane:
        return "Plane"
    if surface_type == GeomAbs_Cylinder:
        return "Cylinder"
    if surface_type == GeomAbs_Cone:
        return "Cone"
    if surface_type == GeomAbs_Sphere:
        return "Sphere"
    if surface_type == GeomAbs_Torus:
        return "Torus"
    if surface_type == GeomAbs_BezierSurface:
        return "BezierSurface"
    if surface_type == GeomAbs_BSplineSurface:
        return "BSplineSurface"
    if surface_type == GeomAbs_SurfaceOfRevolution:
        return "SurfaceOfRevolution"
    if surface_type == GeomAbs_SurfaceOfExtrusion:
        return "SurfaceOfExtrusion"
    if surface_type == GeomAbs_OffsetSurface:
        return "OffsetSurface"
    return "OtherSurface"


def curve_type_to_str(curve_type):
    if curve_type == GeomAbs_Line:
        return "Line"
    if curve_type == GeomAbs_Circle:
        return "Circle"
    if curve_type == GeomAbs_Ellipse:
        return "Ellipse"
    if curve_type == GeomAbs_Hyperbola:
        return "Hyperbola"
    if curve_type == GeomAbs_Parabola:
        return "Parabola"
    if curve_type == GeomAbs_BezierCurve:
        return "BezierCurve"
    if curve_type == GeomAbs_BSplineCurve:
        return "BSplineCurve"
    if curve_type == GeomAbs_OffsetCurve:
        return "OffsetCurve"
    return "OtherCurve"


def get_face_area(face):
    props = GProp_GProps()
    compute_surface_properties(face, props)
    return props.Mass()


def compute_surface_properties(face, props):
    if brepgprop is not None:
        brepgprop.SurfaceProperties(face, props)
        return
    brepgprop_SurfaceProperties(face, props)


def compute_linear_properties(edge, props):
    if brepgprop is not None:
        brepgprop.LinearProperties(edge, props)
        return
    brepgprop_LinearProperties(edge, props)


def get_edge_length(edge):
    props = GProp_GProps()
    compute_linear_properties(edge, props)
    return props.Mass()


def point_to_list(point):
    return [point.X(), point.Y(), point.Z()]


def vec_to_list(vec):
    return [vec.X(), vec.Y(), vec.Z()]


def sub_vec(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def scale_vec(v, s):
    return [v[0] * s, v[1] * s, v[2] * s]


def normalize_vec(v):
    n = norm(v)
    if n < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[0] / n, v[1] / n, v[2] / n]


def orientation_to_str(orientation):
    if orientation == TopAbs_FORWARD:
        return "FORWARD"
    if orientation == TopAbs_REVERSED:
        return "REVERSED"
    if orientation == TopAbs_INTERNAL:
        return "INTERNAL"
    if orientation == TopAbs_EXTERNAL:
        return "EXTERNAL"
    return "UNKNOWN"


def get_face_centroid(face):
    props = GProp_GProps()
    compute_surface_properties(face, props)
    return point_to_list(props.CentreOfMass())


def get_uv_bounds(face):
    if breptools is not None:
        return breptools.UVBounds(face)

    from OCC.Core.BRepTools import BRepTools

    return BRepTools.UVBounds(face)


def get_face_boundary_length(face):
    face_topo = TopologyExplorer(face, ignore_orientation=True)
    local_wires = list(face_topo.wires())

    total_length = 0.0
    total_edge_use_count = 0

    for wire in local_wires:
        wire_exp = WireExplorer(wire)
        ordered_edges = list(wire_exp.ordered_edges())
        for edge in ordered_edges:
            total_length += get_edge_length(edge)
            total_edge_use_count += 1

    return total_length, total_edge_use_count


def sample_face_point_and_normal(face):
    try:
        u_min, u_max, v_min, v_max = get_uv_bounds(face)
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)

        adaptor = BRepAdaptor_Surface(face)
        p = adaptor.Value(u_mid, v_mid)
        props = BRepLProp_SLProps(adaptor, u_mid, v_mid, 1, 1e-6)

        result = {
            "sample_point": [p.X(), p.Y(), p.Z()],
            "sample_normal": None,
        }

        if props.IsNormalDefined():
            n = props.Normal()
            if face.Orientation() == TopAbs_REVERSED:
                n.Reverse()
            result["sample_normal"] = [n.X(), n.Y(), n.Z()]

        return result
    except Exception:
        return {
            "sample_point": None,
            "sample_normal": None,
        }


def dir_to_list(direction):
    return [direction.X(), direction.Y(), direction.Z()]


def orient_dir_for_face(face, direction):
    oriented = dir_to_list(direction)
    if face.Orientation() == TopAbs_REVERSED:
        oriented = [-oriented[0], -oriented[1], -oriented[2]]
    return oriented


def get_face_bbox(face):
    stats = get_shape_bbox_stats(face)
    return {
        "bbox_min": stats["bbox_min"],
        "bbox_max": stats["bbox_max"],
        "bbox_size": stats["bbox_size"],
        "bbox_diag": stats["bbox_diag"],
    }


def get_surface_range_info(face):
    adaptor = BRepAdaptor_Surface(face)
    u_min, u_max, v_min, v_max = get_uv_bounds(face)
    u_span = u_max - u_min
    v_span = v_max - v_min

    info = {
        "u_min": u_min,
        "u_max": u_max,
        "v_min": v_min,
        "v_max": v_max,
        "u_span": u_span,
        "v_span": v_span,
        "is_full_360_u": abs(abs(u_span) - 2.0 * math.pi) < 1e-3,
    }

    for name, method_name in [
        ("is_u_closed", "IsUClosed"),
        ("is_v_closed", "IsVClosed"),
        ("is_u_periodic", "IsUPeriodic"),
        ("is_v_periodic", "IsVPeriodic"),
    ]:
        try:
            info[name] = bool(getattr(adaptor, method_name)())
        except Exception:
            info[name] = False

    return info


def finite_param_values(start, end, sample_count=3):
    if not math.isfinite(start) or not math.isfinite(end):
        return []
    if abs(end - start) < 1e-12:
        return [0.5 * (start + end)]
    if sample_count <= 1:
        return [0.5 * (start + end)]

    margin = 0.05 * abs(end - start)
    lo = start + margin
    hi = end - margin
    if hi <= lo:
        lo = start
        hi = end

    return [
        lo + (hi - lo) * i / (sample_count - 1)
        for i in range(sample_count)
    ]


def summarize_values(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    return {
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def sample_face_curvature_stats(face):
    try:
        adaptor = BRepAdaptor_Surface(face)
        u_min, u_max, v_min, v_max = get_uv_bounds(face)
        u_values = finite_param_values(u_min, u_max, sample_count=3)
        v_values = finite_param_values(v_min, v_max, sample_count=3)
        samples = []

        for u in u_values:
            for v in v_values:
                try:
                    props = BRepLProp_SLProps(adaptor, u, v, 2, 1e-6)
                    item = {
                        "u": u,
                        "v": v,
                    }
                    try:
                        item["mean_curvature"] = props.MeanCurvature()
                    except Exception:
                        item["mean_curvature"] = None
                    try:
                        item["gaussian_curvature"] = props.GaussianCurvature()
                    except Exception:
                        item["gaussian_curvature"] = None
                    try:
                        item["max_curvature"] = props.MaxCurvature()
                    except Exception:
                        item["max_curvature"] = None
                    try:
                        item["min_curvature"] = props.MinCurvature()
                    except Exception:
                        item["min_curvature"] = None
                    samples.append(item)
                except Exception:
                    continue

        return {
            "sample_count": len(samples),
            "mean_curvature": summarize_values([s.get("mean_curvature") for s in samples]),
            "gaussian_curvature": summarize_values([s.get("gaussian_curvature") for s in samples]),
            "max_curvature": summarize_values([s.get("max_curvature") for s in samples]),
            "min_curvature": summarize_values([s.get("min_curvature") for s in samples]),
            "samples": samples,
        }
    except Exception:
        return {
            "sample_count": 0,
            "mean_curvature": summarize_values([]),
            "gaussian_curvature": summarize_values([]),
            "max_curvature": summarize_values([]),
            "min_curvature": summarize_values([]),
            "samples": [],
        }


def get_face_surface_info(face):
    adaptor = BRepAdaptor_Surface(face)
    surface_type = adaptor.GetType()
    surface_type_str = surface_type_to_str(surface_type)
    surface_range = get_surface_range_info(face)

    info = {
        "surface_type": surface_type_str,
        "surface_params": {},
    }

    try:
        if surface_type == GeomAbs_Plane:
            pln = adaptor.Plane()
            d = pln.Axis().Direction()
            info["surface_params"]["plane_geometry_normal"] = dir_to_list(d)
            info["surface_params"]["plane_normal"] = orient_dir_for_face(face, d)

        elif surface_type == GeomAbs_Cylinder:
            cyl = adaptor.Cylinder()
            d = cyl.Axis().Direction()
            loc = cyl.Axis().Location()
            info["surface_params"]["radius"] = cyl.Radius()
            info["surface_params"]["axis_location"] = point_to_list(loc)
            info["surface_params"]["axis_geometry_direction"] = dir_to_list(d)
            info["surface_params"]["axis_direction"] = orient_dir_for_face(face, d)
            info["surface_params"]["height_estimate"] = abs(surface_range["v_span"])
            info["surface_params"]["is_u_closed"] = surface_range["is_u_closed"]
            info["surface_params"]["is_full_360"] = surface_range["is_full_360_u"]

        elif surface_type == GeomAbs_Cone:
            cone = adaptor.Cone()
            d = cone.Axis().Direction()
            loc = cone.Axis().Location()
            info["surface_params"]["ref_radius"] = cone.RefRadius()
            info["surface_params"]["semi_angle"] = cone.SemiAngle()
            info["surface_params"]["axis_location"] = point_to_list(loc)
            info["surface_params"]["axis_geometry_direction"] = dir_to_list(d)
            info["surface_params"]["axis_direction"] = orient_dir_for_face(face, d)
            info["surface_params"]["height_estimate"] = abs(surface_range["v_span"])
            info["surface_params"]["is_u_closed"] = surface_range["is_u_closed"]
            info["surface_params"]["is_full_360"] = surface_range["is_full_360_u"]

        elif surface_type == GeomAbs_Sphere:
            sph = adaptor.Sphere()
            info["surface_params"]["radius"] = sph.Radius()

        elif surface_type == GeomAbs_Torus:
            tor = adaptor.Torus()
            d = tor.Axis().Direction()
            info["surface_params"]["major_radius"] = tor.MajorRadius()
            info["surface_params"]["minor_radius"] = tor.MinorRadius()
            info["surface_params"]["axis_geometry_direction"] = dir_to_list(d)
            info["surface_params"]["axis_direction"] = orient_dir_for_face(face, d)

        elif surface_type == GeomAbs_BezierSurface:
            bez = adaptor.Bezier()
            info["surface_params"]["u_degree"] = bez.UDegree()
            info["surface_params"]["v_degree"] = bez.VDegree()
            info["surface_params"]["num_u_poles"] = bez.NbUPoles()
            info["surface_params"]["num_v_poles"] = bez.NbVPoles()
            info["surface_params"]["is_u_rational"] = bool(bez.IsURational())
            info["surface_params"]["is_v_rational"] = bool(bez.IsVRational())

        elif surface_type == GeomAbs_BSplineSurface:
            bs = adaptor.BSpline()
            info["surface_params"]["u_degree"] = bs.UDegree()
            info["surface_params"]["v_degree"] = bs.VDegree()
            info["surface_params"]["num_u_poles"] = bs.NbUPoles()
            info["surface_params"]["num_v_poles"] = bs.NbVPoles()
            info["surface_params"]["num_u_knots"] = bs.NbUKnots()
            info["surface_params"]["num_v_knots"] = bs.NbVKnots()
            info["surface_params"]["is_u_rational"] = bool(bs.IsURational())
            info["surface_params"]["is_v_rational"] = bool(bs.IsVRational())

        elif surface_type == GeomAbs_SurfaceOfRevolution:
            axis = adaptor.AxeOfRevolution().Direction()
            basis_curve = adaptor.BasisCurve()
            info["surface_params"]["axis_geometry_direction"] = dir_to_list(axis)
            info["surface_params"]["axis_direction"] = orient_dir_for_face(face, axis)
            info["surface_params"]["basis_curve_type"] = curve_type_to_str(basis_curve.GetType())

        elif surface_type == GeomAbs_SurfaceOfExtrusion:
            d = adaptor.Direction()
            basis_curve = adaptor.BasisCurve()
            info["surface_params"]["extrusion_geometry_direction"] = dir_to_list(d)
            info["surface_params"]["extrusion_direction"] = orient_dir_for_face(face, d)
            info["surface_params"]["basis_curve_type"] = curve_type_to_str(basis_curve.GetType())

        elif surface_type == GeomAbs_OffsetSurface:
            basis_surface = adaptor.BasisSurface()
            info["surface_params"]["offset_value"] = adaptor.OffsetValue()
            info["surface_params"]["basis_surface_type"] = surface_type_to_str(basis_surface.GetType())
    except Exception:
        pass

    return info


def get_edge_curve_type(edge):
    adaptor = BRepAdaptor_Curve(edge)
    return curve_type_to_str(adaptor.GetType())


def get_edge_curve_info(edge):
    adaptor = BRepAdaptor_Curve(edge)
    curve_type = adaptor.GetType()
    curve_type_str = curve_type_to_str(curve_type)

    info = {
        "curve_type": curve_type_str,
        "curve_params": {},
    }

    try:
        if curve_type == GeomAbs_Line:
            line = adaptor.Line()
            d = line.Direction()
            p = line.Location()
            info["curve_params"]["location"] = [p.X(), p.Y(), p.Z()]
            info["curve_params"]["direction"] = [d.X(), d.Y(), d.Z()]

        elif curve_type == GeomAbs_Circle:
            circ = adaptor.Circle()
            center = circ.Location()
            axis = circ.Axis().Direction()
            info["curve_params"]["radius"] = circ.Radius()
            info["curve_params"]["center"] = [center.X(), center.Y(), center.Z()]
            info["curve_params"]["axis_direction"] = [axis.X(), axis.Y(), axis.Z()]

        elif curve_type == GeomAbs_Ellipse:
            ell = adaptor.Ellipse()
            center = ell.Location()
            info["curve_params"]["major_radius"] = ell.MajorRadius()
            info["curve_params"]["minor_radius"] = ell.MinorRadius()
            info["curve_params"]["center"] = [center.X(), center.Y(), center.Z()]

        elif curve_type == GeomAbs_Hyperbola:
            hypr = adaptor.Hyperbola()
            center = hypr.Location()
            axis = hypr.Axis().Direction()
            info["curve_params"]["major_radius"] = hypr.MajorRadius()
            info["curve_params"]["minor_radius"] = hypr.MinorRadius()
            info["curve_params"]["center"] = [center.X(), center.Y(), center.Z()]
            info["curve_params"]["axis_direction"] = [axis.X(), axis.Y(), axis.Z()]

        elif curve_type == GeomAbs_Parabola:
            parab = adaptor.Parabola()
            center = parab.Location()
            axis = parab.Axis().Direction()
            info["curve_params"]["focal"] = parab.Focal()
            info["curve_params"]["center"] = [center.X(), center.Y(), center.Z()]
            info["curve_params"]["axis_direction"] = [axis.X(), axis.Y(), axis.Z()]

        elif curve_type == GeomAbs_BezierCurve:
            bez = adaptor.Bezier()
            info["curve_params"]["degree"] = bez.Degree()
            info["curve_params"]["num_poles"] = bez.NbPoles()
            info["curve_params"]["is_rational"] = bool(bez.IsRational())
            info["curve_params"]["is_closed"] = bool(bez.IsClosed())

        elif curve_type == GeomAbs_BSplineCurve:
            bs = adaptor.BSpline()
            info["curve_params"]["degree"] = bs.Degree()
            info["curve_params"]["num_poles"] = bs.NbPoles()
            info["curve_params"]["num_knots"] = bs.NbKnots()
            info["curve_params"]["is_rational"] = bool(bs.IsRational())
            info["curve_params"]["is_closed"] = bool(bs.IsClosed())
            info["curve_params"]["is_periodic"] = bool(bs.IsPeriodic())

        elif curve_type == GeomAbs_OffsetCurve:
            offset_curve = adaptor.OffsetCurve()
            direction = offset_curve.Direction()
            info["curve_params"]["offset_value"] = offset_curve.Offset()
            info["curve_params"]["offset_direction"] = [direction.X(), direction.Y(), direction.Z()]
    except Exception:
        pass

    return info


def get_edge_param_range(edge):
    adaptor = BRepAdaptor_Curve(edge)
    try:
        first = adaptor.FirstParameter()
        last = adaptor.LastParameter()
    except Exception:
        first = 0.0
        last = 0.0
    return first, last


def get_edge_point_at(edge, param):
    adaptor = BRepAdaptor_Curve(edge)
    p = adaptor.Value(param)
    return point_to_list(p)


def get_edge_tangent_at_mid(edge):
    adaptor = BRepAdaptor_Curve(edge)
    first, last = get_edge_param_range(edge)
    mid = 0.5 * (first + last)

    try:
        tangent = adaptor.DN(mid, 1)
        return normalize_vec(vec_to_list(tangent))
    except Exception:
        pass

    try:
        p0 = get_edge_point_at(edge, first)
        p1 = get_edge_point_at(edge, last)
        return normalize_vec(sub_vec(p1, p0))
    except Exception:
        return [0.0, 0.0, 0.0]


def get_edge_vertices_info(edge):
    try:
        topo = TopologyExplorer(edge, ignore_orientation=False)
        vertices = list(topo.vertices())
    except Exception:
        vertices = []

    result = []
    for vertex_id, vertex in enumerate(vertices):
        try:
            p = BRep_Tool.Pnt(vertex)
            result.append({
                "local_vertex_id": vertex_id,
                "point": point_to_list(p),
                "orientation": orientation_to_str(vertex.Orientation()),
            })
        except Exception:
            continue
    return result


def is_edge_degenerated(edge):
    try:
        return bool(BRep_Tool.Degenerated(edge))
    except Exception:
        return False


def is_edge_closed(edge):
    try:
        return bool(BRep_Tool.IsClosed(edge))
    except Exception:
        return False


def is_edge_seam_on_face(edge, face):
    try:
        return bool(BRep_Tool.IsClosed(edge, face))
    except Exception:
        return False


def get_raw_edge_info(edge_id, edge):
    curve_info = get_edge_curve_info(edge)
    first, last = get_edge_param_range(edge)
    start_point = None
    end_point = None
    midpoint = None

    try:
        start_point = get_edge_point_at(edge, first)
        end_point = get_edge_point_at(edge, last)
        midpoint = get_edge_point_at(edge, 0.5 * (first + last))
    except Exception:
        pass

    return {
        "edge_id": edge_id,
        "orientation": orientation_to_str(edge.Orientation()),
        "curve_type": curve_info["curve_type"],
        "curve_params_raw": curve_info["curve_params"],
        "length": get_edge_length(edge),
        "param_range": {
            "first": first,
            "last": last,
            "span": last - first,
        },
        "start_point": start_point,
        "end_point": end_point,
        "midpoint": midpoint,
        "tangent_mid": get_edge_tangent_at_mid(edge),
        "vertices": get_edge_vertices_info(edge),
        "is_closed": is_edge_closed(edge),
        "is_degenerated": is_edge_degenerated(edge),
    }


def build_edge_to_faces(shape, faces, edges):
    global_topo = TopologyExplorer(shape, ignore_orientation=True)

    edge_to_faces = {}
    for edge_id, edge in enumerate(edges):
        connected_faces = list(global_topo.faces_from_edge(edge))

        face_ids = []
        for face in connected_faces:
            face_id = find_shape_id(face, faces)
            if face_id != -1:
                face_ids.append(face_id)

        edge_to_faces[edge_id] = sorted(list(set(face_ids)))

    return edge_to_faces


def build_face_to_edges(faces, edges):
    face_to_edges = {}

    for face_id, face in enumerate(faces):
        face_topo = TopologyExplorer(face, ignore_orientation=True)
        local_edges = list(face_topo.edges())

        edge_ids = []
        for edge in local_edges:
            edge_id = find_shape_id(edge, edges)
            if edge_id != -1:
                edge_ids.append(edge_id)

        face_to_edges[face_id] = sorted(list(set(edge_ids)))

    return face_to_edges


def get_ordered_face_loops(face, edges):
    face_topo = TopologyExplorer(face, ignore_orientation=False)
    local_wires = list(face_topo.wires())
    loops = []

    for wire_id, wire in enumerate(local_wires):
        try:
            ordered_edges = list(WireExplorer(wire).ordered_edges())
        except Exception:
            ordered_edges = list(TopologyExplorer(wire, ignore_orientation=False).edges())

        coedges = []
        for local_edge_order, oriented_edge in enumerate(ordered_edges):
            edge_id = find_shape_id(oriented_edge, edges)
            edge_info = get_edge_curve_info(oriented_edge)
            first, last = get_edge_param_range(oriented_edge)
            coedges.append({
                "order": local_edge_order,
                "edge_id": edge_id,
                "edge_orientation": orientation_to_str(oriented_edge.Orientation()),
                "curve_type": edge_info["curve_type"],
                "param_range": {
                    "first": first,
                    "last": last,
                    "span": last - first,
                },
                "is_reversed": oriented_edge.Orientation() == TopAbs_REVERSED,
                "is_seam_on_face": is_edge_seam_on_face(oriented_edge, face),
                "is_degenerated": is_edge_degenerated(oriented_edge),
            })

        loops.append({
            "loop_id": wire_id,
            "wire_orientation": orientation_to_str(wire.Orientation()),
            "edge_count": len(coedges),
            "coedges": coedges,
        })

    return loops


def build_face_adjacency_from_edge_to_faces(edge_to_faces, num_faces):
    face_adjacency_sets = {face_id: set() for face_id in range(num_faces)}

    for _, face_ids in edge_to_faces.items():
        if len(face_ids) >= 2:
            for i in range(len(face_ids)):
                for j in range(i + 1, len(face_ids)):
                    f1 = face_ids[i]
                    f2 = face_ids[j]
                    face_adjacency_sets[f1].add(f2)
                    face_adjacency_sets[f2].add(f1)

    face_adjacency = {
        face_id: sorted(list(neis))
        for face_id, neis in face_adjacency_sets.items()
    }
    return face_adjacency


def safe_log1p(x):
    return math.log1p(max(0.0, x))


def safe_div(a, b, default=0.0):
    if abs(b) < 1e-12:
        return default
    return a / b


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(v):
    return math.sqrt(max(0.0, dot(v, v)))


def angle_deg(a, b):
    na = norm(a)
    nb = norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    cosv = max(-1.0, min(1.0, dot(a, b) / (na * nb)))
    return math.degrees(math.acos(cosv))


def one_hot(index, dim):
    vec = [0.0] * dim
    if 0 <= index < dim:
        vec[index] = 1.0
    return vec


def get_shape_bbox_stats(shape):
    box = Bnd_Box()
    if brepbndlib is not None:
        brepbndlib.Add(shape, box)
    else:
        from OCC.Core.BRepBndLib import brepbndlib_Add

        brepbndlib_Add(shape, box)

    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    dx = max(0.0, xmax - xmin)
    dy = max(0.0, ymax - ymin)
    dz = max(0.0, zmax - zmin)
    bbox_diag = math.sqrt(dx * dx + dy * dy + dz * dz)

    return {
        "bbox_min": [xmin, ymin, zmin],
        "bbox_max": [xmax, ymax, zmax],
        "bbox_size": [dx, dy, dz],
        "bbox_diag": bbox_diag,
    }


def build_global_face_stats(face_features):
    areas = [feat["area"] for feat in face_features.values()]
    boundaries = [feat["boundary_length"] for feat in face_features.values()]
    mean_edges = [feat["mean_edge_length"] for feat in face_features.values()]

    total_area = sum(areas)
    mean_area = sum(areas) / len(areas) if areas else 0.0
    mean_boundary = sum(boundaries) / len(boundaries) if boundaries else 0.0
    mean_mean_edge = sum(mean_edges) / len(mean_edges) if mean_edges else 0.0

    return {
        "total_face_area": total_area,
        "mean_face_area": mean_area,
        "mean_face_boundary": mean_boundary,
        "mean_face_edge_length": mean_mean_edge,
    }


def extract_face_features(faces, edges, vertices, face_adjacency):
    face_features = {}

    for face_id, face in enumerate(faces):
        face_topo = TopologyExplorer(face, ignore_orientation=True)

        local_wires = list(face_topo.wires())
        local_edges = list(face_topo.edges())
        local_vertices = list(face_topo.vertices())

        area = get_face_area(face)
        boundary_length, boundary_edge_use_count = get_face_boundary_length(face)

        sample_info = sample_face_point_and_normal(face)
        surface_info = get_face_surface_info(face)
        surface_range = get_surface_range_info(face)
        face_bbox = get_face_bbox(face)
        centroid = get_face_centroid(face)
        curvature_stats = sample_face_curvature_stats(face)
        ordered_loops = get_ordered_face_loops(face, edges)

        mean_edge_length = (
            boundary_length / boundary_edge_use_count
            if boundary_edge_use_count > 0 else 0.0
        )

        face_features[face_id] = {
            "surface_type": surface_info["surface_type"],
            "surface_params_raw": surface_info["surface_params"],
            "area": area,
            "boundary_length": boundary_length,
            "mean_edge_length": mean_edge_length,
            "wire_count": len(local_wires),
            "inner_wire_count": max(0, len(local_wires) - 1),
            "unique_edge_count": len(local_edges),
            "unique_vertex_count": len(local_vertices),
            "boundary_edge_use_count": boundary_edge_use_count,
            "adjacency_degree": len(face_adjacency[face_id]),
            "sample_point": sample_info["sample_point"],
            "sample_normal": sample_info["sample_normal"],
            "centroid": centroid,
            "bbox": face_bbox,
            "uv_bounds": {
                "u_min": surface_range["u_min"],
                "u_max": surface_range["u_max"],
                "v_min": surface_range["v_min"],
                "v_max": surface_range["v_max"],
            },
            "surface_range": surface_range,
            "curvature_stats": curvature_stats,
            "ordered_loops": ordered_loops,
        }

    return face_features


def enrich_face_relative_features(face_features, face_adjacency, shape_stats, global_face_stats):
    bbox_diag = shape_stats["bbox_diag"]
    total_face_area = global_face_stats["total_face_area"]
    mean_face_area = global_face_stats["mean_face_area"]
    mean_face_boundary = global_face_stats["mean_face_boundary"]
    mean_face_edge_length = global_face_stats["mean_face_edge_length"]

    for face_id, feat in face_features.items():
        feat["rel_area_to_total"] = safe_div(feat["area"], total_face_area)
        feat["rel_area_to_mean_face"] = safe_div(feat["area"], mean_face_area)
        feat["rel_boundary_to_bbox"] = safe_div(feat["boundary_length"], bbox_diag)
        feat["rel_mean_edge_to_bbox"] = safe_div(feat["mean_edge_length"], bbox_diag)
        feat["rel_boundary_to_mean_face"] = safe_div(feat["boundary_length"], mean_face_boundary)
        feat["rel_mean_edge_to_mean_face"] = safe_div(feat["mean_edge_length"], mean_face_edge_length)

        nei_ids = face_adjacency[face_id]
        if len(nei_ids) > 0:
            nei_area_mean = sum(face_features[n]["area"] for n in nei_ids) / len(nei_ids)
            nei_boundary_mean = sum(face_features[n]["boundary_length"] for n in nei_ids) / len(nei_ids)
            feat["rel_area_to_neighbors"] = safe_div(feat["area"], nei_area_mean)
            feat["rel_boundary_to_neighbors"] = safe_div(feat["boundary_length"], nei_boundary_mean)
        else:
            feat["rel_area_to_neighbors"] = 0.0
            feat["rel_boundary_to_neighbors"] = 0.0

        my_normal = feat["sample_normal"]
        nei_angles = []
        if my_normal is not None:
            for n in nei_ids:
                nei_normal = face_features[n]["sample_normal"]
                if nei_normal is not None:
                    nei_angles.append(angle_deg(my_normal, nei_normal))

        if len(nei_angles) > 0:
            feat["neighbor_angle_mean"] = sum(nei_angles) / len(nei_angles)
            feat["neighbor_angle_max"] = max(nei_angles)
        else:
            feat["neighbor_angle_mean"] = 0.0
            feat["neighbor_angle_max"] = 0.0


def build_surface_type_vocab(face_features):
    _ = face_features
    return FIXED_SURFACE_TYPE_VOCAB


def build_curve_type_vocab(edges):
    _ = edges
    return FIXED_CURVE_TYPE_VOCAB


def get_face_geometry_vector(face_feat):
    surface_type = face_feat["surface_type"]
    surface_params = face_feat.get("surface_params_raw", {})

    radius = 0.0
    secondary_radius = 0.0
    semi_angle = 0.0
    offset_value = 0.0

    axis_dir = [0.0, 0.0, 0.0]
    plane_normal = surface_params.get("plane_normal", [0.0, 0.0, 0.0])
    if plane_normal is None:
        plane_normal = [0.0, 0.0, 0.0]

    if "radius" in surface_params:
        radius = float(surface_params["radius"])
    if "ref_radius" in surface_params:
        radius = float(surface_params["ref_radius"])
    if "major_radius" in surface_params:
        radius = float(surface_params["major_radius"])
    if "minor_radius" in surface_params:
        secondary_radius = float(surface_params["minor_radius"])
    if "semi_angle" in surface_params:
        semi_angle = float(surface_params["semi_angle"])
    if "offset_value" in surface_params:
        offset_value = float(surface_params["offset_value"])

    if "axis_direction" in surface_params:
        axis_dir = surface_params["axis_direction"]
    elif "extrusion_direction" in surface_params:
        axis_dir = surface_params["extrusion_direction"]
    elif "plane_normal" in surface_params:
        axis_dir = surface_params["plane_normal"]

    basis_curve_type = surface_params.get("basis_curve_type", "OtherCurve")
    basis_curve_one_hot = one_hot(
        FIXED_CURVE_TYPE_VOCAB.get(basis_curve_type, FIXED_CURVE_TYPE_VOCAB["OtherCurve"]),
        len(FIXED_CURVE_TYPE_VOCAB),
    )

    surface_flags = [
        1.0 if surface_type == "Plane" else 0.0,
        1.0 if surface_type == "Cylinder" else 0.0,
        1.0 if surface_type == "Cone" else 0.0,
        1.0 if surface_type == "Torus" else 0.0,
        1.0 if surface_type == "SurfaceOfRevolution" else 0.0,
        1.0 if surface_type == "SurfaceOfExtrusion" else 0.0,
    ]

    geom_numeric = [
        safe_log1p(radius),
        safe_log1p(secondary_radius),
        semi_angle,
        safe_log1p(abs(offset_value)),
        axis_dir[0], axis_dir[1], axis_dir[2],
        plane_normal[0], plane_normal[1], plane_normal[2],
    ]

    return surface_flags + geom_numeric + basis_curve_one_hot


def build_face_node_feature_vector(face_feat, surface_type_vocab):
    surface_idx = surface_type_vocab.get(
        face_feat["surface_type"],
        surface_type_vocab["OtherSurface"],
    )
    surface_one_hot = one_hot(surface_idx, len(surface_type_vocab))

    normal = face_feat["sample_normal"]
    if normal is None:
        normal = [0.0, 0.0, 0.0]

    basic_numeric_part = [
        safe_log1p(face_feat["area"]),
        safe_log1p(face_feat["boundary_length"]),
        safe_log1p(face_feat["mean_edge_length"]),
        float(face_feat["wire_count"]),
        float(face_feat["inner_wire_count"]),
        float(face_feat["unique_edge_count"]),
        float(face_feat["unique_vertex_count"]),
        float(face_feat["boundary_edge_use_count"]),
        float(face_feat["adjacency_degree"]),
        normal[0],
        normal[1],
        normal[2],
    ]

    geom_numeric_part = get_face_geometry_vector(face_feat)

    relative_numeric_part = [
        safe_log1p(face_feat["rel_area_to_total"]),
        safe_log1p(face_feat["rel_area_to_mean_face"]),
        safe_log1p(face_feat["rel_boundary_to_bbox"]),
        safe_log1p(face_feat["rel_mean_edge_to_bbox"]),
        safe_log1p(face_feat["rel_boundary_to_mean_face"]),
        safe_log1p(face_feat["rel_mean_edge_to_mean_face"]),
        safe_log1p(face_feat["rel_area_to_neighbors"]),
        safe_log1p(face_feat["rel_boundary_to_neighbors"]),
        face_feat["neighbor_angle_mean"] / 180.0,
        face_feat["neighbor_angle_max"] / 180.0,
    ]

    return surface_one_hot + basic_numeric_part + geom_numeric_part + relative_numeric_part


def build_face_pair_to_shared_edges(edge_to_faces):
    pair_to_shared_edges = {}

    for edge_id, face_ids in edge_to_faces.items():
        if len(face_ids) >= 2:
            for i in range(len(face_ids)):
                for j in range(i + 1, len(face_ids)):
                    f1 = face_ids[i]
                    f2 = face_ids[j]
                    key = (min(f1, f2), max(f1, f2))
                    pair_to_shared_edges.setdefault(key, []).append(edge_id)

    return pair_to_shared_edges


def compute_signed_dihedral(edge, face_feat_1, face_feat_2):
    n1 = face_feat_1.get("sample_normal")
    n2 = face_feat_2.get("sample_normal")
    if n1 is None or n2 is None:
        return {
            "signed_angle_deg": 0.0,
            "abs_angle_deg": 0.0,
            "convexity": "unknown",
            "sign_convention": "atan2(dot(edge_tangent_mid, cross(n1, n2)), dot(n1, n2))",
        }

    n1 = normalize_vec(n1)
    n2 = normalize_vec(n2)
    tangent = get_edge_tangent_at_mid(edge)

    sin_value = dot(tangent, cross(n1, n2))
    cos_value = max(-1.0, min(1.0, dot(n1, n2)))
    signed_angle = math.degrees(math.atan2(sin_value, cos_value))
    abs_angle = abs(angle_deg(n1, n2))

    if abs(signed_angle) < 1.0:
        convexity = "smooth_or_tangent"
    elif signed_angle > 0.0:
        convexity = "convex"
    else:
        convexity = "concave"

    return {
        "signed_angle_deg": signed_angle,
        "abs_angle_deg": abs_angle,
        "convexity": convexity,
        "edge_tangent_mid": tangent,
        "sign_convention": "atan2(dot(edge_tangent_mid, cross(n1, n2)), dot(n1, n2)); positive=convex by this model convention",
    }


def build_face_graph_edges(pair_to_shared_edges, edges, face_features, curve_type_vocab, shape_stats):
    graph_edges = []
    bbox_diag = shape_stats["bbox_diag"]

    for (f1, f2), shared_edge_ids in sorted(pair_to_shared_edges.items()):
        shared_edge_count = len(shared_edge_ids)
        shared_edge_total_length = 0.0
        shared_edge_circle_radius_sum = 0.0
        shared_edge_circle_radius_count = 0
        line_edge_count = 0
        signed_dihedral_values = []
        abs_dihedral_values = []
        convex_edge_count = 0
        concave_edge_count = 0
        smooth_edge_count = 0
        unknown_edge_count = 0
        shared_edge_raw = []

        curve_type_counter = {k: 0 for k in curve_type_vocab.keys()}

        for edge_id in shared_edge_ids:
            edge = edges[edge_id]
            edge_info = get_edge_curve_info(edge)
            curve_type = edge_info["curve_type"]
            curve_params = edge_info["curve_params"]

            shared_edge_total_length += get_edge_length(edge)
            curve_type_counter[curve_type] += 1

            if curve_type == "Line":
                line_edge_count += 1
            if curve_type == "Circle" and "radius" in curve_params:
                shared_edge_circle_radius_sum += float(curve_params["radius"])
                shared_edge_circle_radius_count += 1

            dihedral = compute_signed_dihedral(edge, face_features[f1], face_features[f2])
            signed_dihedral_values.append(dihedral["signed_angle_deg"])
            abs_dihedral_values.append(dihedral["abs_angle_deg"])
            if dihedral["convexity"] == "convex":
                convex_edge_count += 1
            elif dihedral["convexity"] == "concave":
                concave_edge_count += 1
            elif dihedral["convexity"] == "smooth_or_tangent":
                smooth_edge_count += 1
            else:
                unknown_edge_count += 1

            shared_edge_raw.append({
                "edge_id": edge_id,
                "curve_type": curve_type,
                "curve_params_raw": curve_params,
                "length": get_edge_length(edge),
                "is_degenerated": is_edge_degenerated(edge),
                "is_closed": is_edge_closed(edge),
                "signed_dihedral": dihedral,
            })

        curve_hist = [float(curve_type_counter[k]) for k in sorted(curve_type_vocab.keys())]
        same_surface_type = 1.0 if (face_features[f1]["surface_type"] == face_features[f2]["surface_type"]) else 0.0

        n1 = face_features[f1]["sample_normal"]
        n2 = face_features[f2]["sample_normal"]
        normal_angle = angle_deg(n1, n2) if (n1 is not None and n2 is not None) else 0.0

        mean_circle_radius = safe_div(
            shared_edge_circle_radius_sum,
            shared_edge_circle_radius_count,
            default=0.0,
        )
        line_ratio = safe_div(line_edge_count, shared_edge_count, default=0.0)
        signed_dihedral_mean = (
            sum(signed_dihedral_values) / len(signed_dihedral_values)
            if signed_dihedral_values else 0.0
        )
        abs_dihedral_mean = (
            sum(abs_dihedral_values) / len(abs_dihedral_values)
            if abs_dihedral_values else 0.0
        )
        if convex_edge_count > concave_edge_count and convex_edge_count >= smooth_edge_count:
            pair_convexity = "convex"
        elif concave_edge_count > convex_edge_count and concave_edge_count >= smooth_edge_count:
            pair_convexity = "concave"
        elif smooth_edge_count > 0:
            pair_convexity = "smooth_or_tangent"
        else:
            pair_convexity = "unknown"

        edge_attr = [
            float(shared_edge_count),
            safe_log1p(shared_edge_total_length),
            same_surface_type,
            safe_log1p(safe_div(shared_edge_total_length, bbox_diag, default=0.0)),
            normal_angle / 180.0,
            line_ratio,
            safe_log1p(mean_circle_radius),
        ] + curve_hist

        edge_item = {
            "shared_edge_ids": shared_edge_ids,
            "shared_edge_count": shared_edge_count,
            "shared_edge_total_length": shared_edge_total_length,
            "same_surface_type": same_surface_type,
            "normal_angle_deg": normal_angle,
            "signed_dihedral_angle_deg": signed_dihedral_mean,
            "abs_dihedral_angle_deg": abs_dihedral_mean,
            "convexity": pair_convexity,
            "convex_edge_count": convex_edge_count,
            "concave_edge_count": concave_edge_count,
            "smooth_edge_count": smooth_edge_count,
            "unknown_edge_count": unknown_edge_count,
            "line_ratio": line_ratio,
            "mean_circle_radius": mean_circle_radius,
            "shared_edge_raw": shared_edge_raw,
            "edge_attr": edge_attr,
        }

        graph_edges.append({"src": f1, "dst": f2, **edge_item})
        graph_edges.append({"src": f2, "dst": f1, **edge_item})

    return graph_edges


def build_face_graph(shape):
    solids, shells, faces, wires, edges, vertices = collect_global_topology(shape)

    edge_to_faces = build_edge_to_faces(shape, faces, edges)
    face_to_edges = build_face_to_edges(faces, edges)
    face_adjacency = build_face_adjacency_from_edge_to_faces(edge_to_faces, len(faces))
    raw_edges = [get_raw_edge_info(edge_id, edge) for edge_id, edge in enumerate(edges)]

    face_features = extract_face_features(faces, edges, vertices, face_adjacency)

    shape_stats = get_shape_bbox_stats(shape)
    global_face_stats = build_global_face_stats(face_features)
    enrich_face_relative_features(face_features, face_adjacency, shape_stats, global_face_stats)

    surface_type_vocab = build_surface_type_vocab(face_features)
    curve_type_vocab = build_curve_type_vocab(edges)

    nodes = []
    for face_id in range(len(faces)):
        feat = face_features[face_id]
        x = build_face_node_feature_vector(feat, surface_type_vocab)

        nodes.append({
            "face_id": face_id,
            "surface_type": feat["surface_type"],
            "surface_params_raw": feat["surface_params_raw"],
            "area": feat["area"],
            "boundary_length": feat["boundary_length"],
            "mean_edge_length": feat["mean_edge_length"],
            "wire_count": feat["wire_count"],
            "inner_wire_count": feat["inner_wire_count"],
            "unique_edge_count": feat["unique_edge_count"],
            "unique_vertex_count": feat["unique_vertex_count"],
            "adjacency_degree": feat["adjacency_degree"],
            "sample_point": feat["sample_point"],
            "sample_normal": feat["sample_normal"],
            "centroid": feat["centroid"],
            "bbox": feat["bbox"],
            "uv_bounds": feat["uv_bounds"],
            "surface_range": feat["surface_range"],
            "curvature_stats": feat["curvature_stats"],
            "ordered_loops": feat["ordered_loops"],
            "rel_area_to_total": feat["rel_area_to_total"],
            "rel_area_to_mean_face": feat["rel_area_to_mean_face"],
            "rel_boundary_to_bbox": feat["rel_boundary_to_bbox"],
            "rel_mean_edge_to_bbox": feat["rel_mean_edge_to_bbox"],
            "rel_area_to_neighbors": feat["rel_area_to_neighbors"],
            "rel_boundary_to_neighbors": feat["rel_boundary_to_neighbors"],
            "neighbor_angle_mean": feat["neighbor_angle_mean"],
            "neighbor_angle_max": feat["neighbor_angle_max"],
            "x": x,
        })

    pair_to_shared_edges = build_face_pair_to_shared_edges(edge_to_faces)
    graph_edges = build_face_graph_edges(
        pair_to_shared_edges,
        edges,
        face_features,
        curve_type_vocab,
        shape_stats,
    )

    graph = {
        "meta": {
            "extractor_version": "lesson_5_v1",
            "raw_geometry_schema": "face_bbox_centroid_uv_curvature_ordered_loops_edge_params_signed_dihedral_v1",
            "num_solids": len(solids),
            "num_shells": len(shells),
            "num_faces": len(faces),
            "num_topo_edges": len(edges),
            "num_graph_edges": len(graph_edges),
            "node_feature_dim": len(nodes[0]["x"]) if nodes else 0,
            "edge_feature_dim": len(graph_edges[0]["edge_attr"]) if graph_edges else 0,
            "surface_type_vocab": surface_type_vocab,
            "curve_type_vocab": curve_type_vocab,
            "bbox_min": shape_stats["bbox_min"],
            "bbox_max": shape_stats["bbox_max"],
            "bbox_size": shape_stats["bbox_size"],
            "bbox_diag": shape_stats["bbox_diag"],
            "global_face_stats": global_face_stats,
        },
        "nodes": nodes,
        "edges": graph_edges,
        "raw_edges": raw_edges,
        "face_adjacency": face_adjacency,
        "face_to_edges": face_to_edges,
        "edge_to_faces": edge_to_faces,
    }

    return graph


def build_pyg_like_data(graph):
    x = [node["x"] for node in graph["nodes"]]
    edge_index = [
        [edge["src"] for edge in graph["edges"]],
        [edge["dst"] for edge in graph["edges"]],
    ]
    edge_attr = [edge["edge_attr"] for edge in graph["edges"]]

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }


def save_json(data, out_path):
    ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存: {out_path}")


def find_step_files(step_dir):
    patterns = ["*.step", "*.stp", "*.STEP", "*.STP"]
    step_files = []

    for pattern in patterns:
        step_files.extend(glob(os.path.join(step_dir, pattern)))

    return sorted(list(set(step_files)))


def process_one_step(step_path):
    base_name = os.path.splitext(os.path.basename(step_path))[0]

    print("\n====================================")
    print(f"读取 STEP: {step_path}")

    shape = read_step(step_path)
    graph = build_face_graph(shape)
    pyg_like = build_pyg_like_data(graph)

    graph_out_path = os.path.join(GRAPH_DIR, f"{base_name}_graph.json")
    pyg_out_path = os.path.join(GRAPH_DIR, f"{base_name}_pyg_like.json")

    save_json(graph, graph_out_path)
    save_json(pyg_like, pyg_out_path)

    return {
        "step_file": step_path,
        "graph_file": graph_out_path,
        "pyg_like_file": pyg_out_path,
        "num_faces": graph["meta"]["num_faces"],
        "node_feature_dim": graph["meta"]["node_feature_dim"],
        "edge_feature_dim": graph["meta"]["edge_feature_dim"],
    }


def main():
    ensure_dir(GRAPH_DIR)

    step_files = find_step_files(STEP_DIR)
    if len(step_files) == 0:
        raise RuntimeError(f"在目录 {STEP_DIR} 下没有找到任何 STEP 文件")

    summary = []
    failed = []

    for step_path in step_files:
        try:
            result = process_one_step(step_path)
            summary.append(result)
        except Exception as e:
            print(f"[失败] {step_path}")
            print(f"原因: {e}")
            failed.append({
                "step_file": step_path,
                "error": str(e),
            })

    save_json(summary, os.path.join(GRAPH_DIR, "graph_manifest.json"))
    save_json(failed, os.path.join(GRAPH_DIR, "graph_failed.json"))

    print("\n全部 STEP 处理完成。")
    print(f"成功: {len(summary)} 个")
    print(f"失败: {len(failed)} 个")


if __name__ == "__main__":
    main()
