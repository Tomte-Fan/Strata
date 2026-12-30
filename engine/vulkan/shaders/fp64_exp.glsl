// fp64_exp.glsl - exp in float64, from fp64 ARITHMETIC only: this GLSL front-end has no double-precision
// transcendental (`exp` on a double does not compile) and no doubleBitsToDouble either, so the range
// reduction, the series and the power of two are all written out.  |r| <= ln2/2 and fifteen terms leave a
// truncation error below 1e-18 relative, far under the half-ulp that deciding a float's last bit takes.
//
// Shared by silu.comp (elementwise.cu's double formula) and qsa_gate.comp (qsa_gate_apply_f32's double
// sigmoid).  The includer must declare GL_ARB_gpu_shader_fp64.

double pow2i(int k) {
    double s = 1.0, b = 2.0;   // square and multiply; exact for every exponent here
    int e = k < 0 ? -k : k;
    while (e != 0) { if ((e & 1) != 0) s *= b; b *= b; e >>= 1; }
    return k < 0 ? 1.0 / s : s;
}

double exp_d(double x) {
    const double kd = double(int(x * 1.4426950408889634 + (x < 0.0 ? -0.5 : 0.5)));   // round(x / ln2)
    const double r = x - kd * 0.693147180559945309417232121458;                       // |r| <= ln2/2
    double t = 0.0;
    for (int n = 15; n > 0; --n) t = (t + 1.0) * r / double(n);                       // Horner for exp(r) - 1
    return pow2i(int(kd)) * (1.0 + t);
}
