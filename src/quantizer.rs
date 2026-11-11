//! Custom Perceptual Vector Quantizer in 4D Premultiplied Oklab-Alpha Space.
//! Combines sub-linear importance-weighted histogram aggregation, optimal Otsu/Wu
//! variance-minimizing splits, weighted Lloyd's K-Means refinement, perceptual pruning,
//! and 2-Opt TSP palette ordering with tRNS alpha-chunk truncation.

use crate::perceptual::{OklabAlpha, PsychovisualMap, SrgbLut};
use std::collections::HashMap;

#[derive(Clone, Debug)]
struct HistItem {
    color: OklabAlpha,
    weight: f32,
}

#[derive(Clone, Debug)]
struct ColorBox {
    items: Vec<HistItem>,
    centroid: OklabAlpha,
    total_weight: f32,
    weighted_sse: f32,
    max_point_err: f32,
}

impl ColorBox {
    fn from_items(items: Vec<HistItem>) -> Self {
        let mut total_weight = 0.0f32;
        let mut sum_l = 0.0f32;
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        let mut sum_alpha = 0.0f32;

        for it in &items {
            total_weight += it.weight;
            sum_l += it.color.l * it.weight;
            sum_a += it.color.a * it.weight;
            sum_b += it.color.b * it.weight;
            sum_alpha += it.color.alpha * it.weight;
        }

        let centroid = if total_weight > 0.0 {
            OklabAlpha {
                l: sum_l / total_weight,
                a: sum_a / total_weight,
                b: sum_b / total_weight,
                alpha: sum_alpha / total_weight,
            }
        } else {
            OklabAlpha::default()
        };

        let mut weighted_sse = 0.0f32;
        let mut max_point_err = 0.0f32;
        for it in &items {
            let d2 = it.color.dist_sq(centroid);
            weighted_sse += d2 * it.weight;
            let weighted_pt = d2 * it.weight.powf(0.35);
            if weighted_pt > max_point_err {
                max_point_err = weighted_pt;
            }
        }

        Self {
            items,
            centroid,
            total_weight,
            weighted_sse,
            max_point_err,
        }
    }

    /// Priority score for selecting which box to split next.
    /// Balances total weighted SSE with worst-case outlier error so small vivid accents aren't starved.
    fn split_priority(&self) -> f32 {
        if self.items.len() <= 1 {
            return 0.0;
        }
        self.weighted_sse + self.max_point_err * 0.45
    }

    /// Splits the box into two child boxes along its principal variance direction
    /// using an optimal variance-minimizing (Otsu/Wu) threshold.
    fn split(mut self) -> (ColorBox, ColorBox) {
        if self.items.len() <= 2 {
            let right = self.items.split_off(1);
            return (ColorBox::from_items(self.items), ColorBox::from_items(right));
        }

        // Compute weighted variance along each of the 4 perceptual axes
        // plus the principal diagonal in (L, a, b, alpha)
        let mut var = [0.0f32; 4];
        let c = self.centroid.coords();
        for it in &self.items {
            let p = it.color.coords();
            for axis in 0..4 {
                let d = p[axis] - c[axis];
                var[axis] += d * d * it.weight;
            }
        }
        var[0] *= 1.15; // Match lightness perceptual boost

        // Pick dominant axis, or construct principal direction via 2-step power iteration on 4x4 covariance
        let mut cov = [[0.0f32; 4]; 4];
        for it in &self.items {
            let p = it.color.coords();
            let d = [
                (p[0] - c[0]) * 1.07,
                p[1] - c[1],
                p[2] - c[2],
                p[3] - c[3],
            ];
            for i in 0..4 {
                for j in i..4 {
                    cov[i][j] += d[i] * d[j] * it.weight;
                }
            }
        }
        for i in 0..4 {
            for j in 0..i {
                cov[i][j] = cov[j][i];
            }
        }

        // Initialize direction vector with the axis of largest variance
        let mut best_axis = 0;
        for a in 1..4 {
            if var[a] > var[best_axis] {
                best_axis = a;
            }
        }
        let mut dir = [0.0f32; 4];
        dir[best_axis] = 1.0;

        // 4 iterations of power method to align with true principal eigenvector
        for _ in 0..4 {
            let mut next = [0.0f32; 4];
            for i in 0..4 {
                for j in 0..4 {
                    next[i] += cov[i][j] * dir[j];
                }
            }
            let norm = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2] + next[3] * next[3]).sqrt();
            if norm > 1e-8 {
                for i in 0..4 {
                    dir[i] = next[i] / norm;
                }
            }
        }

        // Sort items along principal direction
        self.items.sort_by(|a, b| {
            let pa = a.color.l * 1.07 * dir[0]
                + a.color.a * dir[1]
                + a.color.b * dir[2]
                + a.color.alpha * dir[3];
            let pb = b.color.l * 1.07 * dir[0]
                + b.color.a * dir[1]
                + b.color.b * dir[2]
                + b.color.alpha * dir[3];
            pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Find optimal variance-minimizing split index (maximizes between-class variance:
        // W_left * W_right * ||mu_left - mu_right||^2)
        let total_w = self.total_weight.max(1e-6);
        let total_sum = [
            self.centroid.l * total_w,
            self.centroid.a * total_w,
            self.centroid.b * total_w,
            self.centroid.alpha * total_w,
        ];

        let mut left_w = 0.0f32;
        let mut left_sum = [0.0f32; 4];
        let mut best_idx = self.items.len() / 2;
        let mut best_score = -1.0f32;

        for i in 0..(self.items.len() - 1) {
            let it = &self.items[i];
            left_w += it.weight;
            left_sum[0] += it.color.l * it.weight;
            left_sum[1] += it.color.a * it.weight;
            left_sum[2] += it.color.b * it.weight;
            left_sum[3] += it.color.alpha * it.weight;

            let right_w = total_w - left_w;
            if left_w <= 1e-6 || right_w <= 1e-6 {
                continue;
            }

            let dl = left_sum[0] / left_w - (total_sum[0] - left_sum[0]) / right_w;
            let da = left_sum[1] / left_w - (total_sum[1] - left_sum[1]) / right_w;
            let db = left_sum[2] / left_w - (total_sum[2] - left_sum[2]) / right_w;
            let dalpha = left_sum[3] / left_w - (total_sum[3] - left_sum[3]) / right_w;

            let dist2 = dl * dl * 1.15 + da * da + db * db + dalpha * dalpha;
            let between_var = (left_w * right_w / total_w) * dist2;
            if between_var > best_score {
                best_score = between_var;
                best_idx = i + 1;
            }
        }

        let right_items = self.items.split_off(best_idx.clamp(1, self.items.len() - 1));
        (
            ColorBox::from_items(self.items),
            ColorBox::from_items(right_items),
        )
    }
}

/// Result of perceptual palette quantization.
pub struct QuantizedPalette {
    /// RGBA palette entries (1..=256), ordered for tRNS truncation & smooth Oklab transitions.
    pub rgba_palette: Vec<[u8; 4]>,
    /// Premultiplied Oklab representation of each palette entry for fast perceptual lookups.
    pub oklab_palette: Vec<OklabAlpha>,
}

impl QuantizedPalette {
    /// Finds the nearest palette index and squared perceptual error for a given `OklabAlpha` target.
    #[inline]
    pub fn find_nearest(&self, target: OklabAlpha) -> (u8, f32) {
        let mut best_idx = 0u8;
        let mut best_d2 = f32::MAX;
        for (i, &pal) in self.oklab_palette.iter().enumerate() {
            let d2 = target.dist_sq(pal);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = i as u8;
            }
        }
        (best_idx, best_d2)
    }
}

/// Builds an optimal perceptual palette (up to `max_colors`, <= 256) from an RGBA image
/// and its `PsychovisualMap`.
pub fn build_perceptual_palette(
    rgba: &[u8],
    map: &PsychovisualMap,
    max_colors: usize,
    quality: f32,
) -> QuantizedPalette {
    let max_colors = max_colors.clamp(2, 256);
    let lut = SrgbLut::new();
    let n = rgba.len() / 4;

    // Step 1: Build importance-weighted color histogram.
    // If the image has > 45,000 unique colors, lightly quantize histogram keys (6-7 bits per channel
    // in non-smooth areas, full 8 bits in high-importance gradient areas) to keep K-means fast and accurate.
    let mut exact_counts: HashMap<u32, (f32, f32)> = HashMap::with_capacity(n.min(65536));
    let mut has_full_transparent = false;

    for i in 0..n {
        let a = rgba[i * 4 + 3];
        if a == 0 {
            has_full_transparent = true;
            let entry = exact_counts.entry(0).or_insert((0.0, 0.0));
            entry.0 += 1.0;
            entry.1 += 0.2;
            continue;
        }
        let imp = map.importance[i];
        let r = rgba[i * 4];
        let g = rgba[i * 4 + 1];
        let b = rgba[i * 4 + 2];

        let key = u32::from_le_bytes([r, g, b, a]);
        let entry = exact_counts.entry(key).or_insert((0.0, 0.0));
        entry.0 += 1.0;
        entry.1 += imp;
    }

    // If unique colors exceed 36,000, merge low-importance colors into 6-bit/channel buckets
    if exact_counts.len() > 36_000 {
        let mut merged: HashMap<u32, (f32, f32)> = HashMap::with_capacity(32_768);
        for (key, (count, imp_sum)) in exact_counts {
            let mean_imp = imp_sum / count.max(1.0);
            let bytes = key.to_le_bytes();
            let new_key = if bytes[3] == 0 {
                0
            } else if mean_imp > 1.8 || count >= 8.0 {
                // Keep exact precision for smooth gradients & frequent colors
                key
            } else {
                // Quantize lower 1-2 bits for noisy singletons
                let r = (bytes[0] & 0xFC) | (bytes[0] >> 6);
                let g = (bytes[1] & 0xFC) | (bytes[1] >> 6);
                let b = (bytes[2] & 0xFC) | (bytes[2] >> 6);
                let a = (bytes[3] & 0xFC) | (bytes[3] >> 6);
                u32::from_le_bytes([r, g, b, a])
            };
            let entry = merged.entry(new_key).or_insert((0.0, 0.0));
            entry.0 += count;
            entry.1 += imp_sum;
        }
        exact_counts = merged;
    }

    // Check if the image already has <= max_colors exact colors!
    if exact_counts.len() <= max_colors {
        let mut rgba_palette: Vec<[u8; 4]> =
            exact_counts.keys().map(|k| k.to_le_bytes()).collect();
        sort_palette_for_compression(&mut rgba_palette, &lut);
        let oklab_palette = rgba_palette
            .iter()
            .map(|&c| OklabAlpha::from_rgba(c, &lut))
            .collect();
        return QuantizedPalette {
            rgba_palette,
            oklab_palette,
        };
    }

    // Convert histogram into sub-linearly weighted HistItems
    let mut items: Vec<HistItem> = Vec::with_capacity(exact_counts.len());
    for (&key, &(count, imp_sum)) in &exact_counts {
        let rgba_px = key.to_le_bytes();
        if rgba_px[3] == 0 {
            continue; // We reserve 1 explicit slot for alpha=0 if present
        }
        let mean_imp = (imp_sum / count.max(1.0)).clamp(0.2, 4.0);
        // Sub-linear frequency exponent (0.68) prevents giant flat backgrounds from starving
        // smaller gradients or accent colors, while importance^1.35 protects smooth ramps.
        let weight = count.powf(0.68) * mean_imp.powf(1.35);
        items.push(HistItem {
            color: OklabAlpha::from_rgba(rgba_px, &lut),
            weight,
        });
    }

    let target_opaque_slots = if has_full_transparent {
        max_colors - 1
    } else {
        max_colors
    };

    // Step 2: Principal-Axis Variance-Minimizing Partitioning
    let mut boxes = Vec::with_capacity(target_opaque_slots);
    boxes.push(ColorBox::from_items(items.clone()));

    while boxes.len() < target_opaque_slots {
        // Find box with highest split priority
        let mut best_box_idx = None;
        let mut best_priority = 0.0f32;
        for (i, b) in boxes.iter().enumerate() {
            let p = b.split_priority();
            if p > best_priority {
                best_priority = p;
                best_box_idx = Some(i);
            }
        }
        let Some(idx) = best_box_idx else {
            break;
        };
        let to_split = boxes.swap_remove(idx);
        let (left, right) = to_split.split();
        boxes.push(left);
        boxes.push(right);
    }

    let mut centroids: Vec<OklabAlpha> = boxes.iter().map(|b| b.centroid).collect();

    // Step 3: Weighted Lloyd's K-Means Refinement in OklabAlpha space
    // Run 8 iterations, snapping centroids to valid 8-bit sRGBα in the last 2 iterations.
    let kmeans_iters = if items.len() > 20_000 { 6 } else { 9 };
    let mut sums_l = vec![0.0f32; centroids.len()];
    let mut sums_a = vec![0.0f32; centroids.len()];
    let mut sums_b = vec![0.0f32; centroids.len()];
    let mut sums_alpha = vec![0.0f32; centroids.len()];
    let mut sums_w = vec![0.0f32; centroids.len()];
    let mut cluster_max_err = vec![(0.0f32, OklabAlpha::default()); centroids.len()];

    for iter in 0..kmeans_iters {
        sums_l.fill(0.0);
        sums_a.fill(0.0);
        sums_b.fill(0.0);
        sums_alpha.fill(0.0);
        sums_w.fill(0.0);
        cluster_max_err.fill((0.0, OklabAlpha::default()));

        for it in &items {
            let mut best_c = 0;
            let mut best_d2 = f32::MAX;
            for (c_idx, &cent) in centroids.iter().enumerate() {
                let d2 = it.color.dist_sq(cent);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = c_idx;
                }
            }
            sums_l[best_c] += it.color.l * it.weight;
            sums_a[best_c] += it.color.a * it.weight;
            sums_b[best_c] += it.color.b * it.weight;
            sums_alpha[best_c] += it.color.alpha * it.weight;
            sums_w[best_c] += it.weight;

            let weighted_err = best_d2 * it.weight;
            if weighted_err > cluster_max_err[best_c].0 {
                cluster_max_err[best_c] = (weighted_err, it.color);
            }
        }

        let snap_to_srgb = iter + 2 >= kmeans_iters;
        for c_idx in 0..centroids.len() {
            if sums_w[c_idx] > 0.0 {
                let raw = OklabAlpha {
                    l: sums_l[c_idx] / sums_w[c_idx],
                    a: sums_a[c_idx] / sums_w[c_idx],
                    b: sums_b[c_idx] / sums_w[c_idx],
                    alpha: sums_alpha[c_idx] / sums_w[c_idx],
                };
                centroids[c_idx] = if snap_to_srgb {
                    OklabAlpha::from_rgba(raw.to_rgba(), &lut)
                } else {
                    raw
                };
            } else {
                // Re-seed empty cluster at the worst-error item from the highest-error cluster
                if let Some((best_donor, &(_, far_color))) = cluster_max_err
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1 .0.partial_cmp(&b.1 .0).unwrap_or(std::cmp::Ordering::Equal))
                {
                    if cluster_max_err[best_donor].0 > 0.0 {
                        centroids[c_idx] = far_color;
                        cluster_max_err[best_donor].0 = 0.0;
                    }
                }
            }
        }
    }

    // Step 4: Convert centroids to RGBA, deduplicate exact/near-identical entries
    let mut rgba_palette: Vec<[u8; 4]> = Vec::with_capacity(max_colors);
    if has_full_transparent {
        rgba_palette.push([0, 0, 0, 0]);
    }
    for c in centroids {
        let mut px = c.to_rgba();
        if px[3] == 0 {
            px = [0, 0, 0, 0];
        }
        if !rgba_palette.contains(&px) {
            rgba_palette.push(px);
        }
    }

    // Perceptual deduplication: merge only sub-LSB perceptually indistinguishable centroids
    // so all 256 slots remain available for smooth gradients and semi-transparent alpha ramps.
    let q_norm = (quality / 100.0).clamp(0.05, 1.0);
    let merge_tol = (1.0 - q_norm) * 0.0045 + 0.0008;
    if rgba_palette.len() > 16 {
        // Sort by cluster importance (most important centroids kept first as anchors)
        let merge_tol_sq = merge_tol * merge_tol;
        let mut pruned: Vec<[u8; 4]> = Vec::with_capacity(rgba_palette.len());
        let mut pruned_ok: Vec<OklabAlpha> = Vec::with_capacity(rgba_palette.len());
        for px in rgba_palette {
            let ok = OklabAlpha::from_rgba(px, &lut);
            let is_dup = pruned_ok
                .iter()
                .zip(pruned.iter())
                .any(|(&existing_ok, &existing_px)| {
                    (existing_px[3] == 255) == (px[3] == 255)
                        && (existing_px[3] == 0) == (px[3] == 0)
                        && ok.dist_sq(existing_ok) < merge_tol_sq
                });
            if !is_dup {
                pruned.push(px);
                pruned_ok.push(ok);
            }
        }
        rgba_palette = pruned;
    }

    if rgba_palette.is_empty() {
        rgba_palette.push([0, 0, 0, 255]);
    }

    // Step 5: Sort palette for optimal tRNS truncation and 1D Oklab TSP smoothness
    sort_palette_for_compression(&mut rgba_palette, &lut);

    let oklab_palette = rgba_palette
        .iter()
        .map(|&c| OklabAlpha::from_rgba(c, &lut))
        .collect();

    QuantizedPalette {
        rgba_palette,
        oklab_palette,
    }
}

/// Orders the palette into:
/// 1. `[0, 0, 0, 0]` (if present) at index 0
/// 2. Semi-transparent colors (`1 <= alpha < 255`) ordered along a smooth Oklab path
/// 3. Fully opaque colors (`alpha == 255`) ordered along a smooth 2-Opt TSP Oklab path
///
/// This guarantees the PNG `tRNS` chunk omits all trailing `255` alpha bytes AND makes
/// adjacent colors in gradients map to numerically adjacent palette indices!
pub fn sort_palette_for_compression(palette: &mut Vec<[u8; 4]>, lut: &SrgbLut) {
    let mut transparent_zero = Vec::new();
    let mut semi_transparent = Vec::new();
    let mut opaque = Vec::new();

    for &px in palette.iter() {
        if px[3] == 0 {
            transparent_zero.push([0, 0, 0, 0]);
        } else if px[3] < 255 {
            semi_transparent.push(px);
        } else {
            opaque.push(px);
        }
    }
    transparent_zero.dedup();

    tsp_sort_colors(&mut semi_transparent, lut);
    tsp_sort_colors(&mut opaque, lut);

    palette.clear();
    palette.extend(transparent_zero);
    palette.extend(semi_transparent);
    palette.extend(opaque);
}

fn tsp_sort_colors(colors: &mut Vec<[u8; 4]>, lut: &SrgbLut) {
    if colors.len() <= 2 {
        colors.sort_by_key(|c| (c[3], c[0], c[1], c[2]));
        return;
    }

    let oklabs: Vec<OklabAlpha> = colors.iter().map(|&c| OklabAlpha::from_rgba(c, lut)).collect();
    let n = colors.len();

    // Start from the darkest color
    let mut start_idx = 0;
    for i in 1..n {
        if oklabs[i].l < oklabs[start_idx].l {
            start_idx = i;
        }
    }

    // Greedy nearest-neighbor tour construction
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    order.push(start_idx);
    visited[start_idx] = true;

    for _ in 1..n {
        let last = *order.last().unwrap();
        let mut best_next = 0;
        let mut best_d2 = f32::MAX;
        for j in 0..n {
            if !visited[j] {
                let d2 = oklabs[last].dist_sq(oklabs[j]);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_next = j;
                }
            }
        }
        visited[best_next] = true;
        order.push(best_next);
    }

    // 2-Opt local search refinement to untangle jumps in the 1D palette ordering
    for _pass in 0..4 {
        let mut improved = false;
        for i in 0..(n.saturating_sub(3)) {
            for j in (i + 2)..(n - 1) {
                let a = order[i];
                let b = order[i + 1];
                let c = order[j];
                let d = order[j + 1];
                let cur_cost = oklabs[a].dist_sq(oklabs[b]) + oklabs[c].dist_sq(oklabs[d]);
                let new_cost = oklabs[a].dist_sq(oklabs[c]) + oklabs[b].dist_sq(oklabs[d]);
                if new_cost + 1e-7 < cur_cost {
                    order[(i + 1)..=j].reverse();
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    let sorted: Vec<[u8; 4]> = order.into_iter().map(|i| colors[i]).collect();
    *colors = sorted;
}

