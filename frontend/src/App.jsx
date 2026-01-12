import axios from "axios";
import React, { Component, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";
import {
  Bounds,
  OrbitControls,
  PerspectiveCamera,
  PresentationControls,
  useAnimations,
  useGLTF,
} from "@react-three/drei";

// Allow overriding API base for non-proxied builds: set VITE_API_BASE=http://127.0.0.1:8000
axios.defaults.baseURL = import.meta.env.VITE_API_BASE || "/api";

const BONE_PAIRS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];
const LIVE_FPS = 12;

function HandSkeleton({ frames, fps }) {
  const [frameIdx, setFrameIdx] = useState(0);
  const intervalRef = useRef();

  useEffect(() => {
    setFrameIdx(0);
  }, [frames]);

  useEffect(() => {
    if (!frames || frames.length === 0) {
      return undefined;
    }
    clearInterval(intervalRef.current);
    const ms = 1000 / (fps || 30);
    intervalRef.current = setInterval(() => {
      setFrameIdx((i) => (i + 1) % frames.length);
    }, ms);
    return () => clearInterval(intervalRef.current);
  }, [frames, fps]);

  const positions = useMemo(() => {
    if (!frames || frames.length === 0) return [];
    const current = frames[frameIdx] || frames[0];
    return current.map(([x, y, z]) => [x, -y, z]); // flip Y for a nicer view
  }, [frames, frameIdx]);

  if (!positions.length) return null;

  const bones = useMemo(() => {
    const results = [];
    for (const [a, b] of BONE_PAIRS) {
      const start = new THREE.Vector3(...positions[a]);
      const end = new THREE.Vector3(...positions[b]);
      const dir = new THREE.Vector3().subVectors(end, start);
      const length = dir.length();
      if (length < 1e-4) continue;
      const mid = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
      const quat = new THREE.Quaternion().setFromUnitVectors(
        new THREE.Vector3(0, 1, 0),
        dir.clone().normalize(),
      );
      results.push({ mid, quat, length });
    }
    return results;
  }, [positions]);

  return (
    <>
      {bones.map((bone, idx) => (
        <mesh key={idx} position={bone.mid} quaternion={bone.quat}>
          <cylinderGeometry args={[0.012, 0.012, bone.length, 10]} />
          <meshStandardMaterial color="#7ce7ff" />
        </mesh>
      ))}
    </>
  );
}

function ModelScene({ url }) {
  const gltf = useGLTF(url, true);
  const group = useRef();
  const { actions } = useAnimations(gltf.animations || [], group);

  useEffect(() => {
    if (!gltf?.scene) return;
    gltf.scene.traverse((child) => {
      if (child.isMesh && child.material) {
        if (Array.isArray(child.material)) {
          child.material.forEach((material) => {
            material.side = THREE.DoubleSide;
          });
        } else {
          child.material.side = THREE.DoubleSide;
        }
      }
    });
  }, [gltf]);

  useEffect(() => {
    if (!actions) return;
    Object.values(actions).forEach((action) => {
      if (action) {
        action.reset().setLoop(THREE.LoopRepeat, Infinity).play();
      }
    });
  }, [actions]);

  if (!gltf?.scene) return null;
  return (
    <group ref={group} scale={[1, -1, 1]}>
      <primitive object={gltf.scene} dispose={null} />
    </group>
  );
}

class ModelBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || "GLB load/render failed" };
  }

  componentDidCatch(error) {
    // eslint-disable-next-line no-console
    console.error("GLB load/render failed:", error);
  }

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return (
          <div className="placeholder">
            <p>GLB failed to load: {this.state.message}</p>
            {this.props.fallback}
          </div>
        );
      }
      return null;
    }
    return this.props.children;
  }
}

function HandViewer({ glbUrl, frames, fps, showBones, emptyMessage }) {
  const hasFrames = frames && frames.length > 0;
  const nothingToShow = !glbUrl && !hasFrames;

  if (nothingToShow) {
    return (
      <div className="placeholder">
        <p>{emptyMessage || "Upload a video to preview the reconstructed hand motion."}</p>
      </div>
    );
  }

  return (
    <ModelBoundary
      fallback={
        <div className="placeholder">
          <p>3D preview failed to load.</p>
        </div>
      }
    >
      <Canvas className="preview-canvas" style={{ height: "var(--pane-height)" }}>
        <color attach="background" args={["#0b1224"]} />
        <ambientLight intensity={0.6} />
        <directionalLight position={[3, 3, 3]} intensity={1.0} />
        <PerspectiveCamera makeDefault position={[0, 0, 4]} />
        <OrbitControls target={[0, 0, 0]} />

        <Bounds fit observe margin={1.5}>
          {glbUrl ? (
            <Suspense fallback={null}>
              <PresentationControls global snap>
                <ModelScene url={glbUrl} />
              </PresentationControls>
            </Suspense>
          ) : null}
          {showBones && hasFrames ? <HandSkeleton frames={frames} fps={fps} /> : null}
        </Bounds>
      </Canvas>
    </ModelBoundary>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState(null);
  const [run, setRun] = useState(null);
  const [keypoints, setKeypoints] = useState(null);
  const [glbUrl, setGlbUrl] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [showBones, setShowBones] = useState(false);
  const [mode, setMode] = useState("upload");
  const [liveStatus, setLiveStatus] = useState("idle");
  const [liveError, setLiveError] = useState(null);
  const [liveFrame, setLiveFrame] = useState(null);
  const liveVideoRef = useRef(null);
  const liveCanvasRef = useRef(null);
  const liveLoopRef = useRef({ running: false });

  useEffect(() => {
    return () => {
      if (glbUrl) {
        URL.revokeObjectURL(glbUrl);
      }
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }
      stopLive();
    };
  }, [glbUrl, videoUrl]);

  const handleUpload = (event) => {
    if (mode === "live") {
      return;
    }
    const selected = event.target.files?.[0];
    setFile(selected);
    setError(null);
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    if (selected) setVideoUrl(URL.createObjectURL(selected));
  };

  const handleSubmit = async () => {
    if (!file) {
      setError("Please select a video file first.");
      return;
    }
    setStatus("processing");
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await axios.post("/process", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setRun(res.data);

      const keyRes = await axios.get(res.data.keypoints_url);
      setKeypoints(keyRes.data);

      const glbRes = await axios.get(res.data.glb_url, {
        responseType: "blob",
      });
      const blobUrl = URL.createObjectURL(glbRes.data);
      setGlbUrl(blobUrl);
      setStatus("ready");
    } catch (err) {
      setStatus("error");
      setError(err?.response?.data?.detail || err.message);
    }
  };

  const stopLive = () => {
    liveLoopRef.current.running = false;
    const video = liveVideoRef.current;
    if (video?.srcObject) {
      const tracks = video.srcObject.getTracks();
      tracks.forEach((track) => track.stop());
      video.srcObject = null;
    }
    setLiveStatus("idle");
    setLiveError(null);
    setLiveFrame(null);
  };

  const captureLiveFrame = async () => {
    const video = liveVideoRef.current;
    const canvas = liveCanvasRef.current;
    if (!video || !canvas) return null;
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => {
      canvas.toBlob(resolve, "image/jpeg", 0.7);
    });
  };

  const startLiveLoop = async () => {
    while (liveLoopRef.current.running) {
      const started = performance.now();
      try {
        const blob = await captureLiveFrame();
        if (blob) {
          const formData = new FormData();
          formData.append("file", blob, "frame.jpg");
          const res = await axios.post("/realtime/frame", formData, {
            headers: { "Content-Type": "multipart/form-data" },
          });
          setLiveFrame(res.data?.keypoints || null);
        }
      } catch (err) {
        setLiveError(err?.response?.data?.detail || err.message);
        setLiveStatus("error");
        liveLoopRef.current.running = false;
      }
      const elapsed = performance.now() - started;
      const waitMs = Math.max(0, 1000 / LIVE_FPS - elapsed);
      await new Promise((resolve) => setTimeout(resolve, waitMs));
    }
  };

  const startLive = async () => {
    setLiveError(null);
    setLiveStatus("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      const video = liveVideoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }
      liveLoopRef.current.running = true;
      setLiveStatus("running");
      startLiveLoop();
    } catch (err) {
      setLiveStatus("error");
      setLiveError(err.message || "Camera access failed");
    }
  };

  const toggleMode = (nextMode) => {
    if (nextMode === mode) return;
    if (nextMode === "live") {
      setMode("live");
      setStatus("idle");
      setError(null);
      setShowBones(true);
      startLive();
    } else {
      setMode("upload");
      stopLive();
    }
  };

  const viewerFrames = mode === "live" ? (liveFrame ? [liveFrame] : []) : keypoints?.frames;
  const viewerFps = mode === "live" ? LIVE_FPS : keypoints?.fps;
  const viewerGlb = mode === "live" ? null : glbUrl;
  const viewerExpanded = mode === "live" ? !!liveFrame : !!glbUrl;

  return (
    <div className="page">
      <header>
        <div>
          <p className="eyebrow">Hand-to-3D</p>
          <h1>Upload a recorded hand video, preview the tracked motion, download the GLB.</h1>
          <p className="subtle">
            Backend runs MediaPipe for 21-point keypoints and exports an animated hand GLB.
          </p>
          <div className="controls">
            <label className="upload-btn" data-disabled={mode === "live"}>
              <input
                type="file"
                accept="video/*"
                onChange={handleUpload}
                hidden
                disabled={mode === "live"}
              />
              {mode === "live"
                ? "Upload disabled in live mode"
                : file
                ? `Selected: ${file.name}`
                : "Choose video"}
            </label>
            <button onClick={handleSubmit} disabled={status === "processing" || mode === "live"}>
              {status === "processing" ? "Processing..." : "Process video"}
            </button>
          </div>
          <div className="mode-toggle">
            <button
              className={mode === "upload" ? "mode-btn active" : "mode-btn"}
              onClick={() => toggleMode("upload")}
            >
              Upload mode
            </button>
            <button
              className={mode === "live" ? "mode-btn active" : "mode-btn"}
              onClick={() => toggleMode("live")}
            >
              Live camera
            </button>
            <span className="muted">
              {mode === "live"
                ? liveStatus === "running"
                  ? "Live: streaming"
                  : liveStatus === "starting"
                  ? "Live: requesting camera"
                  : liveStatus === "error"
                  ? "Live: error"
                  : "Live: idle"
                : "Live mode off"}
            </span>
          </div>
          {error && <p className="error">{error}</p>}
          {liveError && <p className="error">{liveError}</p>}
          {run && mode === "upload" && (
            <div className="meta">
              <span>Run: {run.run_id}</span>
              <span>
                Frames: {run.frames} (detected {run.detected_frames})
              </span>
              <span>FPS: {run.fps}</span>
              {glbUrl && (
                <a href={glbUrl} download={`hand_${run.run_id}.glb`}>
                  Download GLB
                </a>
              )}
            </div>
          )}
        </div>
      </header>
      <main className={viewerExpanded ? "panes panes-expanded" : "panes"}>
        <section className={viewerExpanded ? "pane viewer-pane viewer-expanded" : "pane viewer-pane"}>
          <div className="pane-head">
            <h2>Source video</h2>
            <span className="muted">
              {mode === "live"
                ? "Camera feed"
                : file
                ? "Previewing selected file"
                : "Upload to preview"}
            </span>
          </div>
          {mode === "live" ? (
            <>
              <video className="video-player" ref={liveVideoRef} muted playsInline />
              <canvas ref={liveCanvasRef} className="capture-canvas" />
            </>
          ) : videoUrl ? (
            <video className="video-player" src={videoUrl} controls muted />
          ) : (
            <div className="placeholder video-placeholder">
              <p>Select a video to view it here.</p>
            </div>
          )}
        </section>

        <section className="pane">
          <div className="pane-head">
            <h2>3D reconstruction</h2>
            <span className="muted">
              {mode === "live"
                ? liveFrame
                  ? "Live skeleton"
                  : "Waiting for frames"
                : glbUrl
                ? "Showing hand GLB"
                : "No GLB yet"}
            </span>
          </div>
          <div className="viewer-controls">
            <label className="toggle">
              <input
                type="checkbox"
                checked={showBones}
                onChange={(event) => setShowBones(event.target.checked)}
              />
              Show bones
            </label>
            <span className="muted">
              {mode === "live"
                ? liveFrame
                  ? "Live keypoints"
                  : "No live keypoints"
                : keypoints?.frames?.length
                ? "Keypoints ready"
                : "No keypoints yet"}
            </span>
          </div>
          <HandViewer
            glbUrl={viewerGlb}
            frames={viewerFrames}
            fps={viewerFps}
            showBones={showBones}
            emptyMessage={
              mode === "live"
                ? "Waiting for live frames from the camera."
                : "Upload a video to preview the reconstructed hand motion."
            }
          />
        </section>
      </main>
      <footer>
        <p>
          Tip: enable MANO in <code>backend/app/processing.py</code> if you want a higher-fidelity mesh.
        </p>
      </footer>
    </div>
  );
}
