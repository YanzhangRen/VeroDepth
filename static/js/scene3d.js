'use strict';
/* A predicted depth map as a textured surface, WebGL 2. The vertex shader reads depth from a texture, so the only
   per-scene geometry is an index buffer that leaves out the cells torn open at depth edges.
   Axes: x right, y up, z forward (metres), origin at the camera. */
window.Scene3D = (() => {
const HEAD = '#version 300 es\nprecision highp float;precision highp int;';
const SURFACE_V = HEAD + `precision highp usampler2D;uniform usampler2D zt;uniform vec4 K;uniform ivec2 size;uniform mat4 VP;out vec3 P;out vec2 uv;
void main(){int id=gl_VertexID;ivec2 q=ivec2(id%size.x,id/size.x);float z=float(texelFetch(zt,q,0).r)*.01;
P=vec3((float(q.x)-K.z)/K.x*z,(K.w-float(q.y))/K.y*z,z);uv=(vec2(q)+.5)/vec2(size);gl_Position=VP*vec4(P,1.);}`;
/* front: radius reached by the surface and by the photo; look: far limit, depth colour, range rings, glow */
const SURFACE_F = HEAD + `uniform sampler2D photo,ramp;uniform vec2 front;uniform vec4 look;in vec3 P;in vec2 uv;out vec4 o;
void main(){float r=length(P.xz);if(r>front.x)discard;
vec3 c=texture(photo,uv).rgb,d=texture(ramp,vec2(clamp(log(P.z/3.)/3.50656,0.,1.),.5)).rgb;
c=mix(c,d,max(look.y,smoothstep(front.y-2.,front.y,r)));
float g=r/10.,l=abs(fract(g-.5)-.5)/max(fwidth(g),1e-4);c=mix(c,vec3(1.,.86,.7),look.z*(1.-min(l*.7,1.))*step(.5,g));
float a1=(front.x-r)/.7,a2=(front.y-r)/.7;c+=look.w*(exp(-a1*a1)+.55*exp(-a2*a2))*vec3(1.,.58,.32);
float a=(1.-smoothstep(look.x*.62,look.x,r))*smoothstep(0.,.07,uv.y)*smoothstep(0.,.03,uv.x)*(1.-smoothstep(.97,1.,uv.x))*(1.-smoothstep(.95,1.,uv.y));
o=vec4(c*a,a);}`;
const DOT_V = HEAD + `layout(location=0) in vec3 p;uniform mat4 VP;uniform vec3 dot;out float k;
void main(){float r=length(p.xz);k=smoothstep(dot.y,dot.y-.8,r);gl_Position=VP*vec4(p,1.);gl_Position.z-=.004*gl_Position.w;
gl_PointSize=dot.x*clamp(11./gl_Position.w,.5,1.7)*(1.+1.3*exp(-pow((dot.y-r)/1.4,2.)));}`;
const DOT_F = HEAD + `uniform vec3 dot;in float k;out vec4 o;
void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;float core=1.-smoothstep(.34,.44,r),halo=pow(1.-r,2.2)*.6,a=(core+halo)*k*dot.z;
o=vec4((core*vec3(1.,.95,.88)+halo*vec3(1.,.45,.2))*k*dot.z,a*core);}`;
const LINE_V = HEAD + `layout(location=0) in vec3 p;uniform mat4 VP;out float r;void main(){r=length(p.xz);gl_Position=VP*vec4(p,1.);}`;
const LINE_F = HEAD + `uniform vec4 ink;uniform float reach;in float r;out vec4 o;void main(){float a=ink.a*smoothstep(reach,reach-2.,r);o=vec4(ink.rgb*a,a);}`;

function program(gl, v, f) {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); gl.attachShader(p, x); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
  return {p, u};
}
/* cells whose four corners lie on one surface; tolerances grow with range as the ground and side walls do.
   Cells within `trim` pixels of a tear go too: there the photo and the depth edge can disagree. */
function cells(z, w, h, fx, fy, s, far, trim = 2) {
  const nx = Math.floor((w - 1) / s), ny = Math.floor((h - 1) / s), torn = new Uint8Array(nx * ny), wide = new Uint8Array(nx * ny), lim = far * 100, r = Math.max(1, Math.round(trim / s));
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = y * s * w + x * s, a = z[i], b = z[i + s], c = z[i + s * w], d = z[i + s * w + s], lo = Math.min(a, b, c, d);
    if (lo < 50 || lo > lim) { torn[y * nx + x] = 2; continue; }
    const m = lo / 100, tx = (.012 + m / fx * .34) * s * lo, ty = (.012 + m / fy * 1.2) * s * lo;
    if (Math.abs(a - b) > tx || Math.abs(c - d) > tx || Math.abs(a - c) > ty || Math.abs(b - d) > ty) torn[y * nx + x] = 1;
  }
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) if (torn[y * nx + x] === 1) for (let v = Math.max(0, y - r); v <= Math.min(ny - 1, y + r); v++) for (let u = Math.max(0, x - r); u <= Math.min(nx - 1, x + r); u++) if ((u - x) ** 2 + (v - y) ** 2 <= r * r + 1) wide[v * nx + u] = 1;
  const small = Math.round(700 / (s * s)), state = new Uint8Array(nx * ny), queue = new Int32Array(nx * ny);   // drop loose fragments
  for (let k = 0; k < state.length; k++) state[k] = torn[k] || wide[k] ? 1 : 0;
  for (let k = 0; k < state.length; k++) if (!state[k]) {
    let a = 0, b = 0; queue[b++] = k; state[k] = 2;
    while (a < b) { const q = queue[a++], x = q % nx; if (x && !state[q - 1]) { state[q - 1] = 2; queue[b++] = q - 1; } if (x < nx - 1 && !state[q + 1]) { state[q + 1] = 2; queue[b++] = q + 1; } if (q >= nx && !state[q - nx]) { state[q - nx] = 2; queue[b++] = q - nx; } if (q + nx < state.length && !state[q + nx]) { state[q + nx] = 2; queue[b++] = q + nx; } }
    if (b < small) for (let i = 0; i < b; i++) state[queue[i]] = 1;
  }
  const out = new Uint32Array(nx * ny * 6); let n = 0;
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) { if (state[y * nx + x] !== 2) continue; const i = y * s * w + x * s, d = s * w; out[n++] = i; out[n++] = i + d; out[n++] = i + s; out[n++] = i + s; out[n++] = i + d; out[n++] = i + d + s; }
  return out.subarray(0, n);
}
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };

class Scene3D {
  constructor(canvas, ramp) {
    const gl = this.gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: 'high-performance'});
    if (!gl) throw new Error('WebGL 2 is not available');
    this.canvas = canvas; this.surface = program(gl, SURFACE_V, SURFACE_F); this.dot = program(gl, DOT_V, DOT_F); this.line = program(gl, LINE_V, LINE_F);
    this.empty = gl.createVertexArray(); this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    const px = new Uint8Array(256 * 4); for (let i = 0; i < 256; i++) px.set([...ramp(i / 255), 255], i * 4);
    this.ramp = this.texture(gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 0);
  }
  texture(filter) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter === gl.NEAREST ? filter : gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }
  points(a) {
    const gl = this.gl, vao = gl.createVertexArray(), b = gl.createBuffer(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null);
    return {vao, b, n: a.length / 3};
  }
  /* f: camera and radar of the frame, z: Uint16 depth in cm, photo: decoded image, step: grid step in pixels */
  make(f, z, photo, {step = 1, far = 60} = {}) {
    const gl = this.gl, {w, h, fx, fy, cx, cy} = f, s = {f, z, far};
    s.depth = this.texture(gl.NEAREST); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, w, h, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, z);
    s.photo = this.texture(gl.LINEAR_MIPMAP_LINEAR); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo); gl.generateMipmap(gl.TEXTURE_2D);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    const ix = cells(z, w, h, fx, fy, step, far); s.vao = gl.createVertexArray(); gl.bindVertexArray(s.vao); s.ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, s.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ix, gl.STATIC_DRAW); gl.bindVertexArray(null); s.n = ix.length;
    const ys = []; for (let v = h - 26; v < h - 6; v += 3) for (let u = w * .35 | 0; u < w * .65; u += 9) ys.push((v - cy) / fy * z[v * w + u] / 100);
    s.ground = -ys.sort((a, b) => a - b)[ys.length >> 1];
    s.radar = this.points(f.radar.filter(p => p[2] < far).flatMap(([u, v, d]) => [(u - cx) / fx * d, (cy - v) / fy * d, d]));
    const arc = []; for (let r = 10; r < far; r += 10) for (let i = 0, p; i <= 64; i++) { const t = (i / 64 - .5) * 1.5, q = [r * Math.sin(t), s.ground + .02, r * Math.cos(t)]; if (i) arc.push(...p, ...q); p = q; }
    s.arcs = this.points(arc); return s;
  }
  free(s) { const gl = this.gl; for (const t of [s.depth, s.photo]) gl.deleteTexture(t); for (const v of [s.vao, s.radar.vao, s.arcs.vao]) gl.deleteVertexArray(v); for (const b of [s.ib, s.radar.b, s.arcs.b]) gl.deleteBuffer(b); }
  resize(cap = 2) {
    const c = this.canvas, q = Math.min(cap, devicePixelRatio || 1), w = Math.round(c.clientWidth * q), h = Math.round(c.clientHeight * q);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } this.q = q; return [w, h];
  }
  /* orbit around `pivot`; `shift` moves the picture up or down without changing the perspective */
  camera({pivot, yaw, pitch, dist, focal, shift = [0, 0]}) {
    const [W, H] = [this.canvas.width, this.canvas.height], a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(pitch), d = -Math.sin(pitch), [x, y, z] = pivot;
    const V = mul([1, 0, 0, 0, 0, c, d, 0, 0, -d, c, 0, 0, 0, dist, 1], mul([a, 0, -b, 0, 0, 1, 0, 0, b, 0, a, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1]));
    const n = .3, f = 260; this.VP = mul([2 * focal / W, 0, 0, 0, 0, 2 * focal / H, 0, 0, shift[0], shift[1], (f + n) / (f - n), 1, 0, 0, -2 * f * n / (f - n), 0], V); return this.VP;
  }
  project([x, y, z]) { const m = this.VP, w = m[3] * x + m[7] * y + m[11] * z + m[15]; return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * this.canvas.clientWidth, (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * this.canvas.clientHeight, w]; }
  point(s, u, v) { const {w, fx, fy, cx, cy} = s.f, d = s.z[v * w + u] / 100; return [(u - cx) / fx * d, (cy - v) / fy * d, d]; }
  /* nearest visible surface pixel to a canvas position */
  pick(s, px, py, radius = 9) {
    const m = this.VP, {w, h} = s.f, W = this.canvas.clientWidth, H = this.canvas.clientHeight; let best = null, score = Infinity;
    for (let v = 1; v < h - 1; v++) for (let u = 1; u < w - 1; u++) {
      const d = s.z[v * w + u]; if (d < 50 || d > s.far * 100) continue; const [x, y, z] = this.point(s, u, v), q = m[3] * x + m[7] * y + m[11] * z + m[15]; if (q < .3) continue;
      const a = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / q + 1) / 2 * W - px, b = (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / q) / 2 * H - py, e = a * a + b * b;
      if (e < radius * radius) { const t = q + Math.sqrt(e) * .06; if (t < score) { score = t; best = [u, v]; } }
    }
    return best;
  }
  draw(s, {front = [1e3, 1e3], tint = 0, rings = 0, glow = 0, dots = 0, reach = 1e3, arcs = 0, size = 13} = {}) {
    const gl = this.gl; gl.viewport(0, 0, this.canvas.width, this.canvas.height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.disable(gl.BLEND);
    if (front[0] > 0) {
      const {p, u} = this.surface; gl.useProgram(p); gl.uniformMatrix4fv(u.VP, false, this.VP); gl.uniform4f(u.K, s.f.fx, s.f.fy, s.f.cx, s.f.cy); gl.uniform2i(u.size, s.f.w, s.f.h); gl.uniform2f(u.front, ...front); gl.uniform4f(u.look, s.far, tint, rings, glow);
      [[s.depth, u.zt], [s.photo, u.photo], [this.ramp, u.ramp]].forEach(([t, l], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(l, i); });
      gl.bindVertexArray(s.vao); gl.drawElements(gl.TRIANGLES, s.n, gl.UNSIGNED_INT, 0);
    }
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    if (arcs > 0) { const {p, u} = this.line; gl.useProgram(p); gl.uniformMatrix4fv(u.VP, false, this.VP); gl.uniform4f(u.ink, 1, .72, .5, arcs); gl.uniform1f(u.reach, reach); gl.bindVertexArray(s.arcs.vao); gl.drawArrays(gl.LINES, 0, s.arcs.n); }
    if (dots > 0) { const {p, u} = this.dot; gl.useProgram(p); gl.uniformMatrix4fv(u.VP, false, this.VP); gl.uniform3f(u.dot, size * this.q, reach, dots); gl.bindVertexArray(s.radar.vao); gl.drawArrays(gl.POINTS, 0, s.radar.n); }
    gl.depthMask(true); gl.bindVertexArray(null);
  }
}
return Scene3D;
})();
