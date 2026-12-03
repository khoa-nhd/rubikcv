// Pose conversion from the backend convention to Three.js.
// Backend pose: quaternion [w,x,y,z] + t mapping cube frame -> OpenCV camera
// frame (x right, y down, z forward). Three.js camera looks down -z with y up,
// so a cube point X lands at p_three = C·(R·X + t) with C = diag(1,-1,-1)
// (ruling R4). The cube group therefore gets rotation C·R and position C·t.
// C is a 180° rotation about x, i.e. quaternion (w=0, x=1); (0,1,0,0)⊗(w,x,y,z) = (-x, w, -z, y).
import { Quaternion, Vector3 } from 'three';

export function cvPoseToThree(q, t) {
  const [w, x, y, z] = q;
  return {
    quaternion: new Quaternion(w, -z, y, -x).normalize(), // Three order (x,y,z,w)
    position: new Vector3(t[0], -t[1], -t[2]),
  };
}
