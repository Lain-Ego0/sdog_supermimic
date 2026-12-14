// Copyright (c) 2026-2027 zh
/**
 * 内容：Three.js 渲染层：直接读取 MuJoCo WASM 编译后的网格/几何与逐帧 body 位姿，
 *       绘制机器人、地面与参考障碍；不参与物理与策略计算。
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const GEOM_PLANE = 0, GEOM_SPHERE = 2, GEOM_CAPSULE = 3, GEOM_CYLINDER = 5, GEOM_BOX = 6, GEOM_MESH = 7;
const COLLISION_GROUP = 3;

export function createViewer({ canvas, model, data }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d1117);
  scene.fog = new THREE.Fog(0x0d1117, 24, 60);

  // MuJoCo 为 z 向上；Three 默认 y 向上，统一把相机/网格都放进 z 向上坐标系。
  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
  camera.up.set(0, 0, 1);
  camera.position.set(1.75, -1.75, 1.05);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 0.25, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 0.6;
  controls.maxDistance = 20;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.target.set(0, 0, 0.25);

  scene.add(new THREE.HemisphereLight(0xd8e6ff, 0x6a7480, 2.0));
  const fill = new THREE.DirectionalLight(0xdfe8ff, 0.8);
  fill.position.set(-6.0, 4.0, 2.0);
  scene.add(fill);
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(4.0, 8.0, 3.0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -8;
  sun.shadow.camera.right = sun.shadow.camera.top = 8;
  scene.add(sun);

  const grid = new THREE.GridHelper(40, 40, 0x2b3441, 0x1a212b);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.002;
  scene.add(grid);

  // 每个 body 一个场景直属组：逐帧写入 MuJoCo 的世界位姿，避免父子变换重复叠加。
  const bodyGroups = new Array(model.nbody).fill(null);
  for (let body = 1; body < model.nbody; body++) {
    const group = new THREE.Group();
    group.name = model.body(body).name;
    scene.add(group);
    bodyGroups[body] = group;
  }

  const geometries = new Map();
  const color = new THREE.Color();
  const geometryFor = (geom) => {
    const dataId = model.geom_dataid[geom];
    if (model.geom_type[geom] === GEOM_MESH) {
      if (!geometries.has(dataId)) {
        const start = model.mesh_vertadr[dataId];
        const vertexCount = model.mesh_vertnum[dataId];
        const positions = Float32Array.from(model.mesh_vert.slice(start * 3, (start + vertexCount) * 3));
        const faceStart = model.mesh_faceadr[dataId];
        const faceCount = model.mesh_facenum[dataId];
        const indices = Uint32Array.from(model.mesh_face.slice(faceStart * 3, (faceStart + faceCount) * 3));
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));
        geometry.computeVertexNormals();
        geometries.set(dataId, geometry);
      }
      return geometries.get(dataId);
    }
    const size = model.geom_size;
    const base = geom * 3;
    if (model.geom_type[geom] === GEOM_BOX) {
      return new THREE.BoxGeometry(2 * size[base], 2 * size[base + 1], 2 * size[base + 2]);
    }
    if (model.geom_type[geom] === GEOM_PLANE) {
      return new THREE.PlaneGeometry(2 * size[base], 2 * size[base + 1]);
    }
    if (model.geom_type[geom] === GEOM_SPHERE) {
      return new THREE.SphereGeometry(size[base], 16, 12);
    }
    if (model.geom_type[geom] === GEOM_CAPSULE) {
      return new THREE.CapsuleGeometry(size[base], 2 * size[base + 1], 6, 12);
    }
    if (model.geom_type[geom] === GEOM_CYLINDER) {
      return new THREE.CylinderGeometry(size[base], size[base], 2 * size[base + 1], 16);
    }
    return new THREE.BoxGeometry(0.02, 0.02, 0.02);
  };

  // 地图由上千个盒体/棱柱组成：世界固定几何合并成一个 mesh，避免逐 geom 绘制调用。
  const staticGeometries = [];
  const transform = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const position = new THREE.Vector3();
  const scale = new THREE.Vector3(1, 1, 1);
  for (let geom = 0; geom < model.ngeom; geom++) {
    if (model.geom_group[geom] === COLLISION_GROUP) continue;
    const body = model.geom_bodyid[geom];
    const geomPosition = model.geom_pos.slice(geom * 3, geom * 3 + 3);
    const geomQuat = model.geom_quat.slice(geom * 4, geom * 4 + 4);
    if (body === 0) {
      const geometry = geometryFor(geom).clone();
      geometry.deleteAttribute("uv");
      position.set(geomPosition[0], geomPosition[1], geomPosition[2]);
      quat.set(geomQuat[1], geomQuat[2], geomQuat[3], geomQuat[0]);
      transform.compose(position, quat, scale);
      geometry.applyMatrix4(transform);
      staticGeometries.push(geometry);
      continue;
    }
    // 带材质的几何体 geom_rgba 只是占位值，真实颜色在 mat_rgba；MuJoCo 颜色为线性空间。
    const materialId = model.geom_matid[geom];
    const rgba = materialId >= 0 ? model.mat_rgba : model.geom_rgba;
    const offset = (materialId >= 0 ? materialId : geom) * 4;
    color.setRGB(rgba[offset], rgba[offset + 1], rgba[offset + 2], THREE.LinearSRGBColorSpace);
    const material = new THREE.MeshStandardMaterial({
      color, roughness: 0.5, metalness: 0.05, transparent: rgba[offset + 3] < 1,
      opacity: rgba[offset + 3],
    });
    const mesh = new THREE.Mesh(geometryFor(geom), material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.position.set(geomPosition[0], geomPosition[1], geomPosition[2]);
    mesh.quaternion.set(geomQuat[1], geomQuat[2], geomQuat[3], geomQuat[0]);
    bodyGroups[body].add(mesh);
  }
  const merged = mergeGeometries(staticGeometries, false);
  if (!merged) throw new Error("Failed to merge static terrain geometries");
  const terrain = new THREE.Mesh(merged, new THREE.MeshStandardMaterial({ color: 0x9aa2ac, roughness: 0.85, metalness: 0.0 }));
  terrain.receiveShadow = true;
  scene.add(terrain);

  const basePosition = new THREE.Vector3();
  const resize = () => {
    const width = canvas.clientWidth || 1280;
    const height = canvas.clientHeight || 720;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };

  const update = () => {
    for (let body = 1; body < model.nbody; body++) {
      const group = bodyGroups[body];
      const position = data.body(body).xpos;
      const quat = data.body(body).xquat;
      group.position.set(position[0], position[1], position[2]);
      group.quaternion.set(quat[1], quat[2], quat[3], quat[0]);
    }
    basePosition.set(data.qpos[0], data.qpos[1], data.qpos[2]);
    controls.target.lerp(basePosition, 0.2);
    controls.update();
    renderer.render(scene, camera);
  };

  resize();
  window.addEventListener("resize", resize);
  return { update, resize };
}
