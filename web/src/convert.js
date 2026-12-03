// Pose conversion from the backend convention to Three.js.
// Backend pose: quaternion [w,x,y,z] + t mapping cube frame -> OpenCV camera
// frame (x right, y down, z forward). Three.js camera looks down -z with y up,
// so C = diag(1,-1,-1): R' = C·R·C, t' = C·t.
// C is a 180° rotation about x, so C·R·C keeps w,x and negates y,z of q.
import { Quaternion, Vector3 } from 'three';

export function cvPoseToThree(q, t) {
  const [w, x, y, z] = q;
  return {
    quaternion: new Quaternion(x, -y, -z, w).normalize(),
    position: new Vector3(t[0], -t[1], -t[2]),
  };
}
