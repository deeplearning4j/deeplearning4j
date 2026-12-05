/*
 * SPDX-License-Identifier: Apache-2.0
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 */
package org.nd4j.linalg.api.ops.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;

/** Channel-preserving color Jacobian products. */
final class ColorGradientSupport {
    private ColorGradientSupport() { }

    static SDVariable channel(SameDiff sd, SDVariable x, int axis, int channel) {
        return sd.gather(x, new int[]{channel}, axis);
    }

    private static SDVariable[] extremaMasks(SameDiff sd, SDVariable[] rgb, SDVariable extreme) {
        SDVariable r = rgb[0].eq(extreme).castTo(extreme.dataType());
        SDVariable g = rgb[1].eq(extreme).castTo(extreme.dataType()).mul(r.rsub(1));
        return new SDVariable[]{r, g, r.add(g).rsub(1)};
    }

    private static SDVariable[] channels(SameDiff sd, SDVariable x, int axis) {
        return new SDVariable[]{channel(sd, x, axis, 0), channel(sd, x, axis, 1), channel(sd, x, axis, 2)};
    }

    static SDVariable rgbToHsv(SameDiff sd, SDVariable x, int axis) {
        SDVariable[] rgb = channels(sd, x, axis);
        SDVariable max = sd.math().max(rgb[0], sd.math().max(rgb[1], rgb[2]));
        SDVariable min = sd.math().min(rgb[0], sd.math().min(rgb[1], rgb[2]));
        SDVariable c = max.sub(min);
        SDVariable csafe = c.add(c.eq(0).castTo(x.dataType()));
        SDVariable vsafe = max.add(max.eq(0).castTo(x.dataType()));
        SDVariable[] m = extremaMasks(sd, rgb, max);
        SDVariable numerator = rgb[1].sub(rgb[2]).mul(m[0]).add(rgb[2].sub(rgb[0]).mul(m[1]))
                .add(rgb[0].sub(rgb[1]).mul(m[2]));
        SDVariable h = numerator.div(csafe).div(6).add(m[1].div(3)).add(m[2].mul(2.0 / 3.0))
                .add(m[0].mul(rgb[1].lt(rgb[2]).castTo(x.dataType()))).mul(c.neq(0).castTo(x.dataType()));
        SDVariable s = c.div(vsafe).mul(max.neq(0).castTo(x.dataType()));
        return sd.concat(axis, h, s, max);
    }

    static SDVariable rgbVjp(SameDiff sd, SDVariable x, SDVariable eps, int axis) {
        SDVariable[] rgb = channels(sd, x, axis);
        SDVariable[] e = channels(sd, eps, axis);
        SDVariable max = sd.math().max(rgb[0], sd.math().max(rgb[1], rgb[2]));
        SDVariable min = sd.math().min(rgb[0], sd.math().min(rgb[1], rgb[2]));
        SDVariable c = max.sub(min);
        SDVariable csafe = c.add(c.eq(0).castTo(x.dataType()));
        SDVariable vsafe = max.add(max.eq(0).castTo(x.dataType()));
        SDVariable[] mx = extremaMasks(sd, rgb, max);
        SDVariable[] mn = extremaMasks(sd, rgb, min);
        SDVariable numerator = rgb[1].sub(rgb[2]).mul(mx[0]).add(rgb[2].sub(rgb[0]).mul(mx[1]))
                .add(rgb[0].sub(rgb[1]).mul(mx[2]));
        SDVariable[] dn = {mx[2].sub(mx[1]), mx[0].sub(mx[2]), mx[1].sub(mx[0])};
        SDVariable[] result = new SDVariable[3];
        for (int i = 0; i < result.length; i++) {
            SDVariable dc = mx[i].sub(mn[i]);
            SDVariable dh = dn[i].sub(numerator.div(csafe).mul(dc)).div(csafe).div(6)
                    .mul(c.neq(0).castTo(x.dataType()));
            SDVariable ds = dc.sub(c.div(vsafe).mul(mx[i])).div(vsafe)
                    .mul(max.neq(0).castTo(x.dataType()));
            result[i] = e[0].mul(dh).add(e[1].mul(ds)).add(e[2].mul(mx[i]));
        }
        return sd.concat(axis, result);
    }

    static SDVariable hsvVjp(SameDiff sd, SDVariable x, SDVariable eps, int axis) {
        SDVariable[] hsv = channels(sd, x, axis);
        SDVariable[] e = channels(sd, eps, axis);
        SDVariable sector = hsv[0].mul(6);
        SDVariable[] masks = new SDVariable[6];
        SDVariable used = sd.zerosLike(sector);
        for (int i = 0; i < 5; i++) {
            masks[i] = sector.gte(i).castTo(x.dataType()).mul(sector.lt(i + 1).castTo(x.dataType()));
            used = used.add(masks[i]);
        }
        masks[5] = used.rsub(1);
        SDVariable ar = sector.sub(1).mul(masks[1]).add(masks[2]).add(masks[3])
                .add(sector.rsub(5).mul(masks[4]));
        SDVariable ag = sector.rsub(1).mul(masks[0]).add(sector.sub(3).mul(masks[3]))
                .add(masks[4]).add(masks[5]);
        SDVariable ab = masks[0].add(masks[1]).add(sector.rsub(3).mul(masks[2]))
                .add(sector.sub(5).mul(masks[5]));
        SDVariable weighted = e[0].mul(ar).add(e[1].mul(ag)).add(e[2].mul(ab));
        SDVariable dh = e[0].mul(masks[1].sub(masks[4])).add(e[1].mul(masks[3].sub(masks[0])))
                .add(e[2].mul(masks[5].sub(masks[2]))).mul(hsv[1]).mul(hsv[2]).mul(-6);
        SDVariable ds = weighted.mul(hsv[2]).neg();
        SDVariable dv = e[0].add(e[1]).add(e[2]).sub(weighted.mul(hsv[1]));
        return sd.concat(axis, dh, ds, dv);
    }

    static SDVariable linearTranspose(SameDiff sd, SDVariable eps, int axis, double[][] matrix) {
        SDVariable[] g = new SDVariable[3];
        SDVariable e0 = channel(sd, eps, axis, 0);
        SDVariable e1 = channel(sd, eps, axis, 1);
        SDVariable e2 = channel(sd, eps, axis, 2);
        for (int i = 0; i < g.length; i++) {
            g[i] = e0.mul(matrix[i][0]).add(e1.mul(matrix[i][1])).add(e2.mul(matrix[i][2]));
        }
        return sd.concat(axis, g);
    }
}
