// BLAKE3 compression, shared by both shaders. Ported from the official
// repository's src/portable.rs (CC0-1.0 / Apache-2.0), with unrolled rounds.
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Data { uint data[]; };
layout(std430, binding = 1) buffer Cvs { uint cvs[]; };
layout(push_constant) uniform Push { uint first_lo; uint first_hi; uint n; uint src; uint dst; };

const uint IV[8] = uint[8](0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                           0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u);
const uint CHUNK_START = 1u, CHUNK_END = 2u, PARENT = 4u;

#define ROTR(x, k) (((x) >> (k)) | ((x) << (32 - (k))))
#define G(a, b, c, d, x, y) \
    a = a + b + x; d = ROTR(d ^ a, 16); c = c + d; b = ROTR(b ^ c, 12); \
    a = a + b + y; d = ROTR(d ^ a, 8);  c = c + d; b = ROTR(b ^ c, 7);
#define ROUND(a,b,c,d,e,f,g,h,i,j,k,l,mm,nn,o,p) \
    G(s0, s4, s8,  s12, m[a], m[b])   G(s1, s5, s9,  s13, m[c], m[d]) \
    G(s2, s6, s10, s14, m[e], m[f])   G(s3, s7, s11, s15, m[g], m[h]) \
    G(s0, s5, s10, s15, m[i], m[j])   G(s1, s6, s11, s12, m[k], m[l]) \
    G(s2, s7, s8,  s13, m[mm], m[nn]) G(s3, s4, s9,  s14, m[o], m[p])

void compress(inout uint cv[8], in uint m[16], uint lo, uint hi, uint flags) {
    uint s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3], s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
    uint s8 = IV[0], s9 = IV[1], s10 = IV[2], s11 = IV[3], s12 = lo, s13 = hi, s14 = 64u, s15 = flags;
    ROUND(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    ROUND(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
    ROUND(3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1)
    ROUND(10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6)
    ROUND(12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4)
    ROUND(9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7)
    ROUND(11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13)
    cv[0] = s0 ^ s8;  cv[1] = s1 ^ s9;  cv[2] = s2 ^ s10; cv[3] = s3 ^ s11;
    cv[4] = s4 ^ s12; cv[5] = s5 ^ s13; cv[6] = s6 ^ s14; cv[7] = s7 ^ s15;
}
