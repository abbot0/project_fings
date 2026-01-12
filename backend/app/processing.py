import json
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from mediapipe import solutions
from scipy.spatial.transform import Rotation
from pygltflib import (
    ELEMENT_ARRAY_BUFFER,
    ARRAY_BUFFER,
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Buffer,
    BufferView,
    GLTF2,
    Material,
    Mesh,
    Node,
    Primitive,
    Scene,
    Skin,
)

try:
    import torch
    import smplx
except Exception:  # noqa: BLE001
    torch = None
    smplx = None

REALTIME_HANDS = None
REALTIME_LOCK = threading.Lock()

# 21-point MediaPipe hand topology in order
JOINT_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

JOINT_PARENTS = {
    0: None,  # wrist
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 0,
    6: 5,
    7: 6,
    8: 7,
    9: 0,
    10: 9,
    11: 10,
    12: 11,
    13: 0,
    14: 13,
    15: 14,
    16: 15,
    17: 0,
    18: 17,
    19: 18,
    20: 19,
}

BONE_PAIRS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]

MANO_JOINT_ORDER = [
    "wrist",
    "index_mcp",
    "index_pip",
    "index_dip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "pinky_tip",
    "thumb_tip",
]

MANO_MODEL_DIR = os.getenv("MANO_MODEL_DIR")
USE_MANO = os.getenv("USE_MANO", "0") == "1"
USE_RIG = os.getenv("USE_RIG", "0") == "1"
MAX_MORPH_FRAMES = int(os.getenv("MAX_MORPH_FRAMES", "120"))


@dataclass
class ProcessedRun:
    run_id: str
    workdir: Path
    glb_path: Path
    keypoints_path: Path
    fps: float
    frames: int
    detected_frames: int


@dataclass
class ManoFitResult:
    vertices_seq: List[np.ndarray]
    poses_seq: np.ndarray
    faces: np.ndarray
    weights: np.ndarray
    rest_vertices: np.ndarray
    rest_joints: np.ndarray
    parents: np.ndarray
    scale: float


def decode_image_bytes(data: bytes) -> Optional[np.ndarray]:
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return frame


def _get_realtime_hands():
    global REALTIME_HANDS
    if REALTIME_HANDS is None:
        REALTIME_HANDS = solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return REALTIME_HANDS


def close_realtime_hands() -> None:
    global REALTIME_HANDS
    if REALTIME_HANDS is not None:
        REALTIME_HANDS.close()
        REALTIME_HANDS = None


def process_realtime_frame(frame_bgr: np.ndarray) -> Optional[List[List[float]]]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with REALTIME_LOCK:
        hands = _get_realtime_hands()
        result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    coords = [[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark]
    return normalize_frame(coords)


def process_video_to_glb(video_path: Path, target_fps: int = 30) -> ProcessedRun:
    """High-level entry: extract hand keypoints, smooth, and export a stub GLB."""
    keypoints, input_fps = extract_hand_keypoints(video_path, target_fps=target_fps)
    detected_frames = sum(1 for f in keypoints if f is not None)
    filled = interpolate_missing_frames(keypoints)
    normalized = [normalize_frame(frame) for frame in filled]
    smoothed = smooth_sequence(normalized, window=5)

    run_id = uuid.uuid4().hex
    workdir = Path(tempfile.mkdtemp(prefix=f"hand-run-{run_id}-"))
    keypoints_path = workdir / "keypoints.json"
    glb_path = workdir / "hand.glb"

    mano_used = False
    mano_error = None
    if USE_MANO:
        try:
            fit = fit_mano_sequence(smoothed, target_fps)
            if fit:
                export_mano_glb(glb_path, fit, target_fps)
                mano_used = True
        except Exception as exc:  # noqa: BLE001
            mano_error = str(exc)

    if not mano_used:
        rig_path = Path(__file__).resolve().parent / ".." / "assets" / "hand_rig.glb"
    if USE_RIG and rig_path.exists():
        export_with_rig_glb(glb_path, smoothed, target_fps, rig_path)
    else:
        export_bone_mesh_glb(glb_path, smoothed, target_fps)

    payload = {
        "fps": target_fps,
        "input_fps": input_fps,
        "frames": smoothed,
        "mano": {"used": mano_used, "error": mano_error},
    }
    keypoints_path.write_text(json.dumps(payload))

    return ProcessedRun(
        run_id=run_id,
        workdir=workdir,
        glb_path=glb_path,
        keypoints_path=keypoints_path,
        fps=target_fps,
        frames=len(smoothed),
        detected_frames=detected_frames,
    )


def extract_hand_keypoints(
    video_path: Path, target_fps: int = 30
) -> Tuple[List[Optional[List[List[float]]]], float]:
    """Run MediaPipe Hands over a video and return per-frame 21 keypoints."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video at {video_path}")

    input_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    stride = max(int(round(input_fps / target_fps)), 1)

    frames: List[Optional[List[List[float]]]] = []
    frame_idx = 0
    with solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            if result.multi_hand_landmarks:
                lm = result.multi_hand_landmarks[0]
                coords = [[p.x, p.y, p.z] for p in lm.landmark]
                frames.append(coords)
            else:
                frames.append(None)
            frame_idx += 1
    cap.release()
    return frames, input_fps


def interpolate_missing_frames(
    frames: List[Optional[List[List[float]]]]
) -> List[List[List[float]]]:
    """Fill gaps with linear interpolation and repeat edges."""
    if not frames:
        return []

    # Precompute indices of valid frames
    valid_indices = [i for i, f in enumerate(frames) if f is not None]
    if not valid_indices:
        # Nothing detected; return zeros to keep downstream happy
        zeros = [[0.0, 0.0, 0.0] for _ in JOINT_NAMES]
        return [zeros for _ in frames]

    filled: List[List[List[float]]] = []
    last_valid = valid_indices[0]
    for i, frame in enumerate(frames):
        if frame is not None:
            filled.append(frame)
            last_valid = i
            continue

        # Find next valid
        next_valid = next((idx for idx in valid_indices if idx > i), None)
        if next_valid is None:
            # Extend last valid forward
            filled.append(frames[last_valid])
            continue

        alpha = (i - last_valid) / (next_valid - last_valid)
        prev_frame = np.array(frames[last_valid])
        next_frame = np.array(frames[next_valid])
        interp = prev_frame * (1 - alpha) + next_frame * alpha
        filled.append(interp.tolist())
    return filled


def normalize_frame(frame: List[List[float]]) -> List[List[float]]:
    """Root at wrist and scale by wrist-middle_mcp distance for stability."""
    arr = np.array(frame)
    wrist = arr[0]
    middle_mcp = arr[9]
    scale = np.linalg.norm(middle_mcp - wrist)
    if scale < 1e-6:
        scale = 1.0
    HAND_SCALE = 5.0  # bump overall size so the viewer auto-fit is readable
    normalized = ((arr - wrist) / scale) * HAND_SCALE
    return normalized.tolist()


def smooth_sequence(
    frames: List[List[List[float]]], window: int = 5
) -> List[List[List[float]]]:
    """Apply a simple moving average for temporal smoothing."""
    if window <= 1 or len(frames) <= 2:
        return frames
    pad = window // 2
    padded = [frames[0]] * pad + frames + [frames[-1]] * pad

    smoothed: List[List[List[float]]] = []
    for i in range(len(frames)):
        slice_frames = padded[i : i + window]
        arr = np.array(slice_frames)
        avg = np.mean(arr, axis=0)
        smoothed.append(avg.tolist())
    return smoothed


def fit_mano_sequence(frames: List[List[List[float]]], fps: int) -> Optional[ManoFitResult]:
    """Fit MANO pose parameters to MediaPipe keypoints and return per-frame meshes."""
    if torch is None or smplx is None:
        return None
    if not frames:
        return None
    model_dir = (
        Path(MANO_MODEL_DIR)
        if MANO_MODEL_DIR
        else Path(__file__).resolve().parent / ".." / "assets" / "mano"
    )
    if not model_dir.exists():
        return None

    device = "cpu"
    mano_layer = smplx.create(
        str(model_dir),
        model_type="mano",
        use_pca=False,
        is_rhand=True,
        flat_hand_mean=False,
    ).to(device)

    mano_name_to_idx = {name: i for i, name in enumerate(MANO_JOINT_ORDER)}
    mano_to_mediapipe = [mano_name_to_idx[name] for name in JOINT_NAMES]

    betas = torch.zeros((1, 10), device=device)
    num_joints = int(mano_layer.parents.shape[0])
    with torch.no_grad():
        rest_out = mano_layer(
            global_orient=torch.zeros((1, 3), device=device),
            hand_pose=torch.zeros((1, 45), device=device),
            betas=betas,
        )
    rest_vertices = rest_out.vertices[0].detach().cpu().numpy()
    rest_joints = rest_out.joints[0].detach().cpu().numpy()[:num_joints]

    faces = mano_layer.faces.astype(np.uint32)
    weights = mano_layer.lbs_weights.detach().cpu().numpy()

    poses_seq = []
    vertices_seq = []
    scale_value = 1.0
    prev_global = None
    prev_hand = None

    for idx, frame in enumerate(frames):
        target = torch.tensor(frame, dtype=torch.float32, device=device).unsqueeze(0)
        global_orient = (
            prev_global.clone().detach() if prev_global is not None else torch.zeros((1, 3), device=device)
        )
        hand_pose = (
            prev_hand.clone().detach() if prev_hand is not None else torch.zeros((1, 45), device=device)
        )
        global_orient.requires_grad_(True)
        hand_pose.requires_grad_(True)
        scale = torch.tensor([scale_value], device=device, requires_grad=(idx == 0))

        optimizer = torch.optim.Adam([global_orient, hand_pose] + ([scale] if idx == 0 else []), lr=0.05)
        iters = 80 if idx == 0 else 40
        for _ in range(iters):
            out = mano_layer(global_orient=global_orient, hand_pose=hand_pose, betas=betas)
            joints = out.joints[:, mano_to_mediapipe, :]
            pred = joints * scale
            loss = torch.mean((pred - target) ** 2) + 0.001 * torch.mean(hand_pose**2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out = mano_layer(global_orient=global_orient, hand_pose=hand_pose, betas=betas)
            verts = out.vertices[0].detach().cpu().numpy()
        scale_value = float(scale.detach().cpu().item())
        vertices_seq.append(verts * scale_value)
        pose = torch.cat([global_orient.detach(), hand_pose.detach()], dim=1).cpu().numpy().reshape(-1, 3)
        if pose.shape[0] < num_joints:
            pad = np.zeros((num_joints - pose.shape[0], 3), dtype=pose.dtype)
            pose = np.concatenate([pose, pad], axis=0)
        poses_seq.append(pose[:num_joints])
        prev_global = global_orient
        prev_hand = hand_pose

    return ManoFitResult(
        vertices_seq=vertices_seq,
        poses_seq=np.array(poses_seq, dtype=np.float32),
        faces=faces,
        weights=weights,
        rest_vertices=rest_vertices * scale_value,
        rest_joints=rest_joints * scale_value,
        parents=np.array(mano_layer.parents, dtype=np.int32),
        scale=scale_value,
    )


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices)
    tris = vertices[faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    face_normals_len = np.linalg.norm(face_normals, axis=1)
    face_normals = np.divide(
        face_normals,
        face_normals_len[:, None],
        out=np.zeros_like(face_normals),
        where=face_normals_len[:, None] > 1e-8,
    )
    for idx, face in enumerate(faces):
        normals[face] += face_normals[idx]
    norms = np.linalg.norm(normals, axis=1)
    normals = np.divide(normals, norms[:, None], out=np.zeros_like(normals), where=norms[:, None] > 1e-8)
    return normals


def export_mano_glb(output_path: Path, fit: ManoFitResult, fps: int) -> None:
    """Export a skinned MANO mesh with joint rotation animation."""
    if not fit.vertices_seq:
        export_stub_glb(output_path, [], fps)
        return

    frame_indices = list(range(len(fit.vertices_seq)))
    if len(frame_indices) > MAX_MORPH_FRAMES:
        sample = np.linspace(0, len(frame_indices) - 1, MAX_MORPH_FRAMES).astype(int)
        frame_indices = sample.tolist()

    frame_count = len(frame_indices)
    times = (np.array(frame_indices, dtype=np.float32) / float(fps)).astype(np.float32)
    data = bytearray()
    buffer_views: List[BufferView] = []
    accessors: List[Accessor] = []

    def pad4():
        padding = (4 - (len(data) % 4)) % 4
        if padding:
            data.extend(b"\x00" * padding)

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        offset = len(data)
        data.extend(raw)
        pad4()
        buffer_views.append(
            BufferView(
                buffer=0,
                byteOffset=offset,
                byteLength=len(raw),
                target=target,
            )
        )
        return len(buffer_views) - 1

    def add_accessor(
        view_idx: int,
        component_type: int,
        count: int,
        type_str: str,
        min_vals: Optional[List[float]] = None,
        max_vals: Optional[List[float]] = None,
    ) -> int:
        accessors.append(
            Accessor(
                bufferView=view_idx,
                componentType=component_type,
                count=count,
                type=type_str,
                min=min_vals,
                max=max_vals,
            )
        )
        return len(accessors) - 1

    vertices = fit.rest_vertices.astype(np.float32)
    normals = _compute_vertex_normals(vertices, fit.faces).astype(np.float32)
    indices = fit.faces.astype(np.uint32).ravel()

    weights = fit.weights.astype(np.float32)
    top4_idx = np.argsort(weights, axis=1)[:, -4:]
    top4_w = np.take_along_axis(weights, top4_idx, axis=1)
    sums = top4_w.sum(axis=1, keepdims=True)
    top4_w = np.divide(top4_w, sums, out=np.zeros_like(top4_w), where=sums > 1e-8)
    order = np.argsort(-top4_w, axis=1)
    top4_idx = np.take_along_axis(top4_idx, order, axis=1).astype(np.uint16)
    top4_w = np.take_along_axis(top4_w, order, axis=1)

    pos_view = add_view(vertices.tobytes(), target=ARRAY_BUFFER)
    norm_view = add_view(normals.tobytes(), target=ARRAY_BUFFER)
    idx_view = add_view(indices.tobytes(), target=ELEMENT_ARRAY_BUFFER)
    joints_view = add_view(top4_idx.tobytes(), target=ARRAY_BUFFER)
    weights_view = add_view(top4_w.tobytes(), target=ARRAY_BUFFER)

    pos_accessor = add_accessor(
        pos_view,
        component_type=5126,
        count=len(vertices),
        type_str="VEC3",
        min_vals=vertices.min(axis=0).tolist(),
        max_vals=vertices.max(axis=0).tolist(),
    )
    norm_accessor = add_accessor(
        norm_view,
        component_type=5126,
        count=len(normals),
        type_str="VEC3",
        min_vals=normals.min(axis=0).tolist(),
        max_vals=normals.max(axis=0).tolist(),
    )
    idx_accessor = add_accessor(
        idx_view,
        component_type=5125,
        count=len(indices),
        type_str="SCALAR",
    )
    joints_accessor = add_accessor(
        joints_view,
        component_type=5123,
        count=len(top4_idx),
        type_str="VEC4",
    )
    weights_accessor = add_accessor(
        weights_view,
        component_type=5126,
        count=len(top4_w),
        type_str="VEC4",
    )

    mesh = Mesh(
        primitives=[
            Primitive(
                attributes={
                    "POSITION": pos_accessor,
                    "NORMAL": norm_accessor,
                    "JOINTS_0": joints_accessor,
                    "WEIGHTS_0": weights_accessor,
                },
                indices=idx_accessor,
                material=0,
                mode=4,
            )
        ]
    )

    num_joints = fit.parents.shape[0]
    nodes: List[Node] = [Node(name=f"joint_{i}") for i in range(num_joints)]
    root_nodes: List[int] = []
    rest_joints = fit.rest_joints
    for idx, parent in enumerate(fit.parents):
        if parent < 0:
            root_nodes.append(idx)
            nodes[idx].translation = rest_joints[idx].tolist()
        else:
            nodes[parent].children = nodes[parent].children or []
            nodes[parent].children.append(idx)
            nodes[idx].translation = (rest_joints[idx] - rest_joints[parent]).tolist()

    ibm = []
    for joint in rest_joints:
        mat = np.eye(4, dtype=np.float32)
        mat[:3, 3] = -joint
        ibm.append(mat)
    ibm = np.stack(ibm, axis=0).reshape(-1)
    ibm_view = add_view(ibm.tobytes(), target=None)
    ibm_accessor = add_accessor(
        ibm_view,
        component_type=5126,
        count=num_joints,
        type_str="MAT4",
    )
    skin = Skin(
        inverseBindMatrices=ibm_accessor,
        joints=list(range(num_joints)),
        skeleton=root_nodes[0] if root_nodes else 0,
    )

    mesh_node_index = len(nodes)
    nodes.append(Node(name="mano_mesh", mesh=0, skin=0))

    time_view = add_view(times.tobytes(), target=None)
    time_accessor = add_accessor(
        time_view,
        component_type=5126,
        count=frame_count,
        type_str="SCALAR",
        min_vals=[float(times.min())],
        max_vals=[float(times.max())],
    )

    anim_samplers: List[AnimationSampler] = []
    anim_channels: List[AnimationChannel] = []
    poses_seq = fit.poses_seq[frame_indices]
    for joint_idx in range(num_joints):
        rotations = poses_seq[:, joint_idx, :]
        rotations = Rotation.from_rotvec(rotations).as_quat().astype(np.float32)
        view = add_view(rotations.tobytes(), target=None)
        out_accessor = add_accessor(
            view,
            component_type=5126,
            count=frame_count,
            type_str="VEC4",
        )
        sampler_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=out_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=sampler_idx,
                target=AnimationChannelTarget(node=joint_idx, path="rotation"),
            )
        )

    gltf = GLTF2(
        asset=Asset(version="2.0"),
        buffers=[Buffer(byteLength=len(data))],
        bufferViews=buffer_views,
        accessors=accessors,
        meshes=[mesh],
        materials=[Material(pbrMetallicRoughness={"baseColorFactor": [0.85, 0.8, 0.78, 1.0]}, doubleSided=True)],
        nodes=nodes,
        scenes=[Scene(nodes=[mesh_node_index] + root_nodes)],
        animations=[Animation(samplers=anim_samplers, channels=anim_channels, name="mano_pose")],
        skins=[skin],
    )
    gltf.extras = {
        "note": "MANO skinned hand mesh with joint rotation animation.",
        "frames": frame_count,
        "fps": fps,
    }
    gltf.scene = 0
    gltf.set_binary_blob(data)
    gltf.save_binary(str(output_path))


def _quat_from_unit_vectors(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    dot = float(np.dot(v0, v1))
    if dot < -0.999999:
        axis = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float32), v0)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), v0)
        axis = axis / np.linalg.norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float32)
    cross = np.cross(v0, v1)
    s = np.sqrt((1.0 + dot) * 2.0)
    inv_s = 1.0 / s
    return np.array([cross[0] * inv_s, cross[1] * inv_s, cross[2] * inv_s, 0.5 * s], dtype=np.float32)


def _make_cylinder(
    radius: float = 0.02, height: float = 1.0, segments: int = 12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = []
    norms = []
    idxs = []
    half = height * 0.5
    for i in range(segments):
        angle = (i / segments) * np.pi * 2.0
        x = np.cos(angle) * radius
        z = np.sin(angle) * radius
        verts.append([x, -half, z])
        verts.append([x, half, z])
        norm = np.array([x, 0.0, z])
        norm = norm / (np.linalg.norm(norm) + 1e-8)
        norms.append(norm.tolist())
        norms.append(norm.tolist())
    for i in range(segments):
        a = i * 2
        b = i * 2 + 1
        c = ((i + 1) % segments) * 2
        d = ((i + 1) % segments) * 2 + 1
        idxs.extend([a, b, c, c, b, d])
    return (
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(idxs, dtype=np.uint16),
    )


def export_bone_mesh_glb(output_path: Path, frames: List[List[List[float]]], fps: int) -> None:
    """Export animated bone capsules so the mesh follows the keypoints."""
    if not frames:
        export_stub_glb(output_path, frames, fps)
        return

    frames_np = np.array(frames, dtype=np.float32)
    frame_count = len(frames_np)
    times = np.arange(frame_count, dtype=np.float32) / float(fps)

    ref_len = np.linalg.norm(frames_np[0, 9, :] - frames_np[0, 0, :])
    if ref_len < 1e-6:
        ref_len = 1.0
    radius = max(0.015, ref_len * 0.08)

    positions, normals, indices = _make_cylinder(radius=radius, height=1.0, segments=12)

    data = bytearray()
    buffer_views: List[BufferView] = []
    accessors: List[Accessor] = []

    def pad4():
        padding = (4 - (len(data) % 4)) % 4
        if padding:
            data.extend(b"\x00" * padding)

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        offset = len(data)
        data.extend(raw)
        pad4()
        buffer_views.append(
            BufferView(
                buffer=0,
                byteOffset=offset,
                byteLength=len(raw),
                target=target,
            )
        )
        return len(buffer_views) - 1

    def add_accessor(
        view_idx: int,
        component_type: int,
        count: int,
        type_str: str,
        min_vals: Optional[List[float]] = None,
        max_vals: Optional[List[float]] = None,
    ) -> int:
        accessors.append(
            Accessor(
                bufferView=view_idx,
                componentType=component_type,
                count=count,
                type=type_str,
                min=min_vals,
                max=max_vals,
            )
        )
        return len(accessors) - 1

    pos_view = add_view(positions.tobytes(), target=ARRAY_BUFFER)
    norm_view = add_view(normals.tobytes(), target=ARRAY_BUFFER)
    idx_view = add_view(indices.tobytes(), target=ELEMENT_ARRAY_BUFFER)

    pos_accessor = add_accessor(
        pos_view,
        component_type=5126,
        count=len(positions),
        type_str="VEC3",
        min_vals=positions.min(axis=0).tolist(),
        max_vals=positions.max(axis=0).tolist(),
    )
    norm_accessor = add_accessor(
        norm_view,
        component_type=5126,
        count=len(normals),
        type_str="VEC3",
        min_vals=normals.min(axis=0).tolist(),
        max_vals=normals.max(axis=0).tolist(),
    )
    idx_accessor = add_accessor(
        idx_view,
        component_type=5123,
        count=len(indices),
        type_str="SCALAR",
    )

    mesh = Mesh(
        primitives=[
            Primitive(
                attributes={"POSITION": pos_accessor, "NORMAL": norm_accessor},
                indices=idx_accessor,
                material=0,
                mode=4,
            )
        ]
    )

    time_view = add_view(times.tobytes(), target=None)
    time_accessor = add_accessor(
        time_view,
        component_type=5126,
        count=frame_count,
        type_str="SCALAR",
        min_vals=[float(times.min())],
        max_vals=[float(times.max())],
    )

    nodes: List[Node] = []
    anim_samplers: List[AnimationSampler] = []
    anim_channels: List[AnimationChannel] = []

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for bone_idx, (a, b) in enumerate(BONE_PAIRS):
        start = frames_np[0, a, :]
        end = frames_np[0, b, :]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            direction = up.copy()
            length = 1e-6
        direction = direction / length
        quat = _quat_from_unit_vectors(up, direction)
        mid = (start + end) * 0.5

        node_index = len(nodes)
        nodes.append(
            Node(
                name=f"bone_{bone_idx}",
                mesh=0,
                translation=mid.tolist(),
                rotation=quat.tolist(),
                scale=[1.0, length, 1.0],
            )
        )

        translations = np.zeros((frame_count, 3), dtype=np.float32)
        rotations = np.zeros((frame_count, 4), dtype=np.float32)
        scales = np.zeros((frame_count, 3), dtype=np.float32)
        for i in range(frame_count):
            s = frames_np[i, a, :]
            e = frames_np[i, b, :]
            d = e - s
            l = float(np.linalg.norm(d))
            if l < 1e-6:
                d = up.copy()
                l = 1e-6
            d = d / l
            q = _quat_from_unit_vectors(up, d)
            m = (s + e) * 0.5
            translations[i] = m
            rotations[i] = q
            scales[i] = [1.0, l, 1.0]

        trans_view = add_view(translations.tobytes(), target=None)
        trans_accessor = add_accessor(
            trans_view,
            component_type=5126,
            count=frame_count,
            type_str="VEC3",
        )
        rot_view = add_view(rotations.tobytes(), target=None)
        rot_accessor = add_accessor(
            rot_view,
            component_type=5126,
            count=frame_count,
            type_str="VEC4",
        )
        scale_view = add_view(scales.tobytes(), target=None)
        scale_accessor = add_accessor(
            scale_view,
            component_type=5126,
            count=frame_count,
            type_str="VEC3",
        )

        sampler_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=trans_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=sampler_idx,
                target=AnimationChannelTarget(node=node_index, path="translation"),
            )
        )

        sampler_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=rot_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=sampler_idx,
                target=AnimationChannelTarget(node=node_index, path="rotation"),
            )
        )

        sampler_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=scale_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=sampler_idx,
                target=AnimationChannelTarget(node=node_index, path="scale"),
            )
        )

    gltf = GLTF2(
        asset=Asset(version="2.0"),
        buffers=[Buffer(byteLength=len(data))],
        bufferViews=buffer_views,
        accessors=accessors,
        meshes=[mesh],
        materials=[Material(pbrMetallicRoughness={"baseColorFactor": [0.8, 0.9, 1.0, 1.0]}, doubleSided=True)],
        nodes=nodes,
        scenes=[Scene(nodes=list(range(len(nodes))))],
        animations=[Animation(samplers=anim_samplers, channels=anim_channels, name="bone_mesh")],
    )
    gltf.extras = {
        "note": "Animated bone mesh cylinders following MediaPipe keypoints.",
        "frames": frame_count,
        "fps": fps,
    }
    gltf.scene = 0
    gltf.set_binary_blob(data)
    gltf.save_binary(str(output_path))


def export_stub_glb(output_path: Path, frames: List[List[List[float]]], fps: int) -> None:
    """Create a minimal GLB with scene + metadata so the pipeline runs end-to-end."""
    gltf = GLTF2(
        asset=Asset(version="2.0"),
        scenes=[Scene(nodes=[0])],
        nodes=[Node(name="hand_root", translation=[0, 0, 0])],
    )
    gltf.extras = {
        "note": "Stub GLB; replace with a rigged hand + animation baking.",
        "frames": len(frames),
        "fps": fps,
        "joints": JOINT_NAMES,
    }
    gltf.scene = 0
    gltf.save_binary(str(output_path))


def export_rigged_glb(output_path: Path, frames: List[List[List[float]]], fps: int) -> None:
    """
    Export a lightweight GLB with:
    - Skinned, low-poly hand mesh bound to MediaPipe joints
    - Nodes for each joint (MediaPipe topology)
    - Translation animation per joint (one sampler/channel each)
    """
    if not frames:
        export_stub_glb(output_path, frames, fps)
        return

    frame_count = len(frames)
    times = np.arange(frame_count, dtype=np.float32) / float(fps)
    data = bytearray()
    buffer_views: List[BufferView] = []
    accessors: List[Accessor] = []

    def pad4():
        padding = (4 - (len(data) % 4)) % 4
        if padding:
            data.extend(b"\x00" * padding)

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        offset = len(data)
        data.extend(raw)
        pad4()
        buffer_views.append(
            BufferView(
                buffer=0,
                byteOffset=offset,
                byteLength=len(raw),
                target=target,
            )
        )
        return len(buffer_views) - 1

    def add_accessor(
        view_idx: int,
        component_type: int,
        count: int,
        type_str: str,
        min_vals: Optional[List[float]] = None,
        max_vals: Optional[List[float]] = None,
    ) -> int:
        accessors.append(
            Accessor(
                bufferView=view_idx,
                componentType=component_type,
                count=count,
                type=type_str,
                min=min_vals,
                max=max_vals,
            )
        )
        return len(accessors) - 1

    # Shared input times accessor for all samplers
    time_view = add_view(times.tobytes(), target=None)
    time_accessor = add_accessor(
        time_view,
        component_type=5126,  # FLOAT
        count=frame_count,
        type_str="SCALAR",
        min_vals=[float(times.min())],
        max_vals=[float(times.max())],
    )

    frames_np = np.array(frames, dtype=np.float32)  # (F, 21, 3)
    ref_len = np.linalg.norm(frames_np[0, 9, :] - frames_np[0, 0, :])
    if ref_len < 1e-6:
        ref_len = 1.0
    mesh_scale = ref_len / 0.35

    # Build per-joint output accessors (local offsets for hierarchy)
    output_accessors: List[int] = []
    for j in range(len(JOINT_NAMES)):
        parent = JOINT_PARENTS[j]
        if parent is None:
            coords = frames_np[:, j, :]
        else:
            coords = frames_np[:, j, :] - frames_np[:, parent, :]
        view = add_view(coords.tobytes(), target=None)
        mins = coords.min(axis=0).tolist()
        maxs = coords.max(axis=0).tolist()
        output_accessors.append(
            add_accessor(
                view,
                component_type=5126,  # FLOAT
                count=frame_count,
                type_str="VEC3",
                min_vals=mins,
                max_vals=maxs,
            )
        )

    # Low-poly hand mesh (palm + simple finger strips), skinned to joints
    palm = [
        (-0.25, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (-0.25, 0.35, 0.0),
        (0.25, 0.35, 0.0),
    ]

    fingers = []
    finger_x = [-0.18, -0.09, 0.0, 0.09, 0.18]
    finger_tip_y = [0.6, 0.75, 0.8, 0.75, 0.7]
    finger_width = 0.035
    finger_joint_targets = [
        (2, 4),  # thumb mcp -> tip
        (5, 8),  # index mcp -> tip
        (9, 12),  # middle
        (13, 16),  # ring
        (17, 20),  # pinky
    ]
    for x, tip_y in zip(finger_x, finger_tip_y):
        fingers.extend(
            [
                (x - finger_width, 0.35, 0.0),
                (x + finger_width, 0.35, 0.0),
                (x - finger_width, tip_y, 0.0),
                (x + finger_width, tip_y, 0.0),
            ]
        )

    positions_list = palm + fingers
    positions = np.array(positions_list, dtype=np.float32) * mesh_scale
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (positions.shape[0], 1))

    # Triangles: palm + each finger quad
    indices = [
        0,
        1,
        2,
        2,
        1,
        3,  # palm
    ]
    finger_base = len(palm)
    for i in range(5):
        offset = finger_base + i * 4
        indices.extend(
            [
                offset,
                offset + 1,
                offset + 2,
                offset + 2,
                offset + 1,
                offset + 3,
            ]
        )
    indices = np.array(indices, dtype=np.uint16)

    # Skin weights: palm -> wrist (0); fingers -> respective tip joint
    joints_attr = []
    weights_attr = []
    # palm
    for _ in palm:
        joints_attr.append([0, 0, 0, 0])
        weights_attr.append([1.0, 0.0, 0.0, 0.0])
    # fingers
    for idx, _ in enumerate(fingers):
        finger_idx = idx // 4  # 0..4
        base_joint, tip_joint = finger_joint_targets[finger_idx]
        # base verts (0,1) -> base joint; tip verts (2,3) -> tip joint
        is_tip_vert = (idx % 4) >= 2
        joint_target = tip_joint if is_tip_vert else base_joint
        joints_attr.append([joint_target, 0, 0, 0])
        weights_attr.append([1.0, 0.0, 0.0, 0.0])

    joints_arr = np.array(joints_attr, dtype=np.uint16)
    weights_arr = np.array(weights_attr, dtype=np.float32)

    pos_view = add_view(positions.tobytes(), target=ARRAY_BUFFER)
    norm_view = add_view(normals.tobytes(), target=ARRAY_BUFFER)
    idx_view = add_view(indices.tobytes(), target=ELEMENT_ARRAY_BUFFER)
    joints_view = add_view(joints_arr.tobytes(), target=ARRAY_BUFFER)
    weights_view = add_view(weights_arr.tobytes(), target=ARRAY_BUFFER)

    pos_accessor = add_accessor(
        pos_view,
        component_type=5126,  # FLOAT
        count=len(positions),
        type_str="VEC3",
        min_vals=positions.min(axis=0).tolist(),
        max_vals=positions.max(axis=0).tolist(),
    )
    norm_accessor = add_accessor(
        norm_view,
        component_type=5126,  # FLOAT
        count=len(normals),
        type_str="VEC3",
        min_vals=normals.min(axis=0).tolist(),
        max_vals=normals.max(axis=0).tolist(),
    )
    idx_accessor = add_accessor(
        idx_view,
        component_type=5123,  # UNSIGNED_SHORT
        count=len(indices),
        type_str="SCALAR",
    )
    joints_accessor = add_accessor(
        joints_view,
        component_type=5123,  # UNSIGNED_SHORT
        count=len(joints_arr),
        type_str="VEC4",
    )
    weights_accessor = add_accessor(
        weights_view,
        component_type=5126,  # FLOAT
        count=len(weights_arr),
        type_str="VEC4",
    )

    mesh = Mesh(
        primitives=[
            Primitive(
                attributes={
                    "POSITION": pos_accessor,
                    "NORMAL": norm_accessor,
                    "JOINTS_0": joints_accessor,
                    "WEIGHTS_0": weights_accessor,
                },
                indices=idx_accessor,
                material=0,
                mode=4,  # TRIANGLES
            )
        ]
    )

    nodes: List[Node] = [
        Node(name=JOINT_NAMES[i], children=[], translation=None)
        for i in range(len(JOINT_NAMES))
    ]
    root_nodes: List[int] = []
    for idx, parent in JOINT_PARENTS.items():
        if parent is None:
            root_nodes.append(idx)
            nodes[idx].translation = frames_np[0, idx, :].tolist()
        else:
            nodes[parent].children.append(idx)
            nodes[idx].translation = (frames_np[0, idx, :] - frames_np[0, parent, :]).tolist()

    # Skin (identity inverse bind)
    ibm = np.repeat(np.eye(4, dtype=np.float32)[None, ...], len(JOINT_NAMES), axis=0).reshape(-1)
    ibm_view = add_view(ibm.tobytes(), target=None)
    ibm_accessor = add_accessor(
        ibm_view,
        component_type=5126,  # FLOAT
        count=len(JOINT_NAMES),
        type_str="MAT4",
    )
    skin = Skin(
        inverseBindMatrices=ibm_accessor,
        joints=list(range(len(JOINT_NAMES))),
        skeleton=0,  # wrist
    )

    # Mesh node skinned to the joints
    mesh_node_index = len(nodes)
    nodes.append(
        Node(
            name="hand_mesh",
            mesh=0,
            skin=0,
        )
    )

    # Animation with per-joint translation channels
    anim_samplers: List[AnimationSampler] = []
    anim_channels: List[AnimationChannel] = []
    for j, out_accessor in enumerate(output_accessors):
        sampler_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=out_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=sampler_idx,
                target=AnimationChannelTarget(node=j, path="translation"),
            )
        )

    gltf = GLTF2(
        asset=Asset(version="2.0"),
        buffers=[Buffer(byteLength=len(data))],
        bufferViews=buffer_views,
        accessors=accessors,
        meshes=[mesh],
        materials=[Material(pbrMetallicRoughness={"baseColorFactor": [0.8, 0.9, 1.0, 1.0]}, doubleSided=True)],
        nodes=nodes,
        scenes=[Scene(nodes=[mesh_node_index] + root_nodes)],
        animations=[Animation(samplers=anim_samplers, channels=anim_channels)],
        skins=[skin],
    )
    gltf.extras = {
        "note": "Procedural skinned hand GLB (low-poly mesh bound to MediaPipe joints). Replace with a detailed skinned hand as needed.",
        "frames": frame_count,
        "fps": fps,
        "joints": JOINT_NAMES,
    }
    gltf.scene = 0
    gltf.set_binary_blob(data)
    gltf.save_binary(str(output_path))


def export_with_rig_glb(
    output_path: Path, frames: List[List[List[float]]], fps: int, rig_path: Path
) -> None:
    """Retarget keypoints onto a provided skinned hand rig GLB."""
    if not frames:
        export_stub_glb(output_path, frames, fps)
        return

    gltf = GLTF2().load_binary(str(rig_path))
    if gltf.bufferViews is None:
        gltf.bufferViews = []
    if gltf.accessors is None:
        gltf.accessors = []
    if gltf.animations is None:
        gltf.animations = []

    name_to_idx = {n.name: i for i, n in enumerate(gltf.nodes or []) if n and n.name}
    # Mapping MediaPipe joints -> rig node names
    rig_map = [
        (0, "hand.R_02"),  # wrist
        (1, "thumb_base.R_03"),
        (2, "thumb_01.R_08"),
        (3, "thumb_02.R_09"),
        (4, "thumb_03.R_010"),
        (5, "index_base.R_012"),
        (6, "index_01.R_017"),
        (7, "index_02.R_018"),
        (8, "index_03.R_019"),
        (9, "middle_base.R_020"),
        (10, "middle_01.R_025"),
        (11, "middle_02.R_026"),
        (12, "middle_03.R_027"),
        (13, "ring_base.R_028"),
        (14, "ring_01.R_033"),
        (15, "ring_02.R_034"),
        (16, "ring_03.R_035"),
        (17, "pinky_base.R_036"),
        (18, "pinky_01.R_041"),
        (19, "pinky_02.R_042"),
        (20, "pinky_03.R_043"),
    ]

    mapped = []
    for mp_idx, name in rig_map:
        if name not in name_to_idx:
            raise RuntimeError(f"Rig node '{name}' not found in {rig_path}")
        mapped.append((mp_idx, name_to_idx[name]))

    frames_np = np.array(frames, dtype=np.float32)  # (F,21,3)
    frame_count = len(frames_np)
    times = np.arange(frame_count, dtype=np.float32) / float(fps)

    data = bytearray(gltf.binary_blob() or b"")
    buffer_idx = 0

    def pad4():
        padding = (4 - (len(data) % 4)) % 4
        if padding:
            data.extend(b"\x00" * padding)

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        offset = len(data)
        data.extend(raw)
        pad4()
        gltf.bufferViews.append(
            BufferView(
                buffer=buffer_idx,
                byteOffset=offset,
                byteLength=len(raw),
                target=target,
            )
        )
        return len(gltf.bufferViews) - 1

    def add_accessor(
        view_idx: int,
        component_type: int,
        count: int,
        type_str: str,
        min_vals: Optional[List[float]] = None,
        max_vals: Optional[List[float]] = None,
    ) -> int:
        gltf.accessors.append(
            Accessor(
                bufferView=view_idx,
                componentType=component_type,
                count=count,
                type=type_str,
                min=min_vals,
                max=max_vals,
            )
        )
        return len(gltf.accessors) - 1

    time_view = add_view(times.tobytes(), target=None)
    time_accessor = add_accessor(
        time_view,
        component_type=5126,
        count=frame_count,
        type_str="SCALAR",
        min_vals=[float(times.min())],
        max_vals=[float(times.max())],
    )

    anim_samplers: List[AnimationSampler] = []
    anim_channels: List[AnimationChannel] = []

    for mp_idx, node_idx in mapped:
        coords = frames_np[:, mp_idx, :]  # (F,3)
        view = add_view(coords.tobytes(), target=None)
        mins = coords.min(axis=0).tolist()
        maxs = coords.max(axis=0).tolist()
        out_accessor = add_accessor(
            view,
            component_type=5126,
            count=frame_count,
            type_str="VEC3",
            min_vals=mins,
            max_vals=maxs,
        )
        samp_idx = len(anim_samplers)
        anim_samplers.append(
            AnimationSampler(
                input=time_accessor,
                output=out_accessor,
                interpolation="LINEAR",
            )
        )
        anim_channels.append(
            AnimationChannel(
                sampler=samp_idx,
                target=AnimationChannelTarget(node=node_idx, path="translation"),
            )
        )

    gltf.animations = [
        Animation(
            samplers=anim_samplers,
            channels=anim_channels,
            name="mediapipe_translation",
        )
    ]

    gltf.buffers[buffer_idx].byteLength = len(data)
    gltf.set_binary_blob(data)
    gltf.save_binary(str(output_path))
