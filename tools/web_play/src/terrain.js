// Copyright (c) 2026-2027 zh
/**
 * 内容：比赛地图高程查询：读取导出工具生成的 2 cm 栅格，用与训练 ParkourSurface 相同的
 *       双线性插值与域外夹取，保证策略看到的地形高度与训练一致。
 */

export function createTerrain(contract, buffer) {
  const { origin, resolution, shape } = contract.heightmap;
  const [countX, countY] = shape;
  const values = new Float32Array(buffer);
  if (values.length !== countX * countY) {
    throw new Error(`Heightmap size mismatch: ${values.length} != ${countX * countY}`);
  }
  return {
    resolution,
    origin,
    shape,
    height(x, y) {
      // 与训练一致：把查询点夹到栅格内 1.001 个单元，再做双线性插值。
      const gx = Math.min(Math.max((x - origin[0]) / resolution, 0), countX - 1.001);
      const gy = Math.min(Math.max((y - origin[1]) / resolution, 0), countY - 1.001);
      const ix = Math.floor(gx);
      const iy = Math.floor(gy);
      const fx = gx - ix;
      const fy = gy - iy;
      const base = iy * countX + ix;
      const h00 = values[base];
      const h01 = values[base + 1];
      const h10 = values[base + countX];
      const h11 = values[base + countX + 1];
      return (h00 * (1 - fx) + h01 * fx) * (1 - fy) + (h10 * (1 - fx) + h11 * fx) * fy;
    },
  };
}
