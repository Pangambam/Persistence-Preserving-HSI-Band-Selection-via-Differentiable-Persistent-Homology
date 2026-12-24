function [X_clean, land_labels, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, gt, n_landmarks, spatial_weight, standardize_bands)
% EXTRACT_SPATIAL_LANDMARKS Summarizes an H x W x B HSI cube into n_landmarks.
%
%   [X_clean, land_labels, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, gt, n_landmarks, spatial_weight, standardize_bands)
%
%   Inputs:
%     cube              - H x W x B reflectance/radiance cube (globally scaled).
%     gt                - Optional ROI mask (pass [] for strictly unsupervised operation).
%     n_landmarks       - Number of spatial-spectral superpixel landmarks (default: 34).
%     spatial_weight    - Spatial coordinate weight in clustering (default: 0.05).
%     standardize_bands - If true (default), per-band z-score normalizes non-zero
%                         pixels before averaging into X_clean (balancing VNIR/SWIR
%                         variance while preserving invariant SNR = band_v / u_noise).
%
%   Returns:
%     - X_clean:     m x B superpixel mean spectra
%     - land_labels: m x 1 majority ground-truth label per superpixel (or [] when gt is empty)
%     - X_half1, X_half2: m x B split-half superpixel mean spectra
%     - u_noise_2d:  B x 1 edge-preserving 2D local 4-neighbor H0 noise energy
%                    (75%-88% trimmed mean of horizontal/vertical neighbor diffs)

    if nargin < 2, gt = []; end
    if nargin < 3 || isempty(n_landmarks), n_landmarks = 34; end
    if nargin < 4 || isempty(spatial_weight), spatial_weight = 0.05; end
    if nargin < 5 || isempty(standardize_bands), standardize_bands = true; end

    [H, W, B] = size(cube);
    N = H * W;
    cube_d = double(cube);

    % Unsupervised non-zero sensor support (excludes zero-padded dark borders without gt)
    if ~isempty(gt)
        gt_vec = gt(:);
        fg_idx = find(gt_vec > 0);
        nz_mask = (gt > 0);
    else
        gt_vec = [];
        nz_mask = any(abs(cube_d) > 1e-12, 3);
        fg_idx = find(nz_mask(:));
        if isempty(fg_idx)
            nz_mask = true(H, W);
            fg_idx = (1:N)';
        end
    end

    % Compute physical 2D local 4-neighbor H0 noise energy BEFORE per-band z-scoring
    if nargout >= 5
        u_noise_2d = compute_trimmed_2d_noise(cube_d, nz_mask);
    else
        u_noise_2d = [];
    end

    % Subsample pixel index list BEFORE allocating large feature matrices (memory-safe on Pavia Centre)
    n_fg = numel(fg_idx);
    if n_fg > 45000
        step_fg = ceil(n_fg / 45000);
        fg_idx = fg_idx(1:step_fg:n_fg);
        n_fg = numel(fg_idx);
    end

    [rr_sub, cc_sub] = ind2sub([H, W], fg_idx);
    C_fg = [rr_sub(:) / max(H, 1), cc_sub(:) / max(W, 1)];
    if ~isempty(gt_vec)
        gt_fg = gt_vec(fg_idx);
    else
        gt_fg = zeros(n_fg, 1);
    end

    X_all = reshape(cube_d, N, B);
    X_fg = X_all(fg_idx, :);

    % Blind per-band variance balancing across VNIR/SWIR (dead-band safe)
    if standardize_bands
        b_mean = mean(X_fg, 1);
        b_std = std(X_fg, 0, 1);
        med_std = max(median(b_std), 1e-12);
        b_std(b_std < 1e-6 * med_std) = 1.0;
        X_fg = (X_fg - b_mean) ./ b_std;
        if ~isempty(u_noise_2d)
            u_noise_2d = u_noise_2d ./ (b_std(:) .^ 2);
        end
    end

    m = min(n_landmarks, n_fg);
    if m == n_fg
        X_clean = X_fg;
        X_half1 = X_fg;
        X_half2 = X_fg;
        land_labels = gt_fg;
        return;
    end

    % Spatial-spectral features for balanced superpixel clustering
    % (uses robust median-IQR / range scaling so noisy bands don't dominate clustering)
    X_med = median(X_fg, 1);
    X_iqr = iqr_fallback(X_fg);
    X_scaled = (X_fg - X_med) ./ X_iqr;
    if ~isempty(u_noise_2d)
        bv_fg = max(var(X_fg, 0, 1)', 1e-12);
        snr_fg = bv_fg ./ max(u_noise_2d, 1e-12);
        clean_fg = double(snr_fg >= 0.11 * max(median(snr_fg), 1e-12))';
        if sum(clean_fg) >= max(3, round(0.3 * B))
            X_scaled = X_scaled .* clean_fg;
        end
    end
    feat = [X_scaled / sqrt(B), spatial_weight * C_fg];

    % Deterministic k-means++ seeding + 10 Lloyd iterations
    rng(0);
    centers = zeros(m, size(feat, 2));
    centers(1, :) = feat(1, :);
    min_d2 = sum((feat - centers(1, :)) .^ 2, 2);

    for k = 2:m
        probs = min_d2 / (sum(min_d2) + 1e-12);
        cdf = cumsum(probs);
        nxt = find(cdf >= rand(), 1, 'first');
        if isempty(nxt), nxt = k; end
        centers(k, :) = feat(nxt, :);
        min_d2 = min(min_d2, sum((feat - centers(k, :)) .^ 2, 2));
    end

    assign = ones(n_fg, 1);
    for it = 1:10
        d2_mat = sum(feat .^ 2, 2) + sum(centers .^ 2, 2)' - 2.0 * (feat * centers');
        [~, assign] = min(d2_mat, [], 2);
        for k = 1:m
            mem = (assign == k);
            if any(mem)
                centers(k, :) = mean(feat(mem, :), 1);
            end
        end
    end

    X_clean = zeros(m, B);
    X_half1 = zeros(m, B);
    X_half2 = zeros(m, B);
    land_labels = zeros(m, 1);
    keep = false(m, 1);
    for k = 1:m
        mem_idx = find(assign == k);
        if ~isempty(mem_idx)
            keep(k) = true;
            X_clean(k, :) = mean(X_fg(mem_idx, :), 1);
            if numel(mem_idx) >= 2
                h1 = mem_idx(1:2:end);
                h2 = mem_idx(2:2:end);
                X_half1(k, :) = mean(X_fg(h1, :), 1);
                X_half2(k, :) = mean(X_fg(h2, :), 1);
            else
                X_half1(k, :) = X_clean(k, :);
                X_half2(k, :) = X_clean(k, :);
            end
            if ~isempty(gt)
                land_labels(k) = mode(gt_fg(mem_idx));
            end
        end
    end
    X_clean = X_clean(keep, :);
    X_half1 = X_half1(keep, :);
    X_half2 = X_half2(keep, :);
    land_labels = land_labels(keep);
end

function s = iqr_fallback(X)
    Xs = sort(X, 1);
    n = size(Xs, 1);
    q1 = Xs(max(1, round(0.25 * n)), :);
    q3 = Xs(min(n, round(0.75 * n)), :);
    s = q3 - q1;
    s(s < 1e-8) = 1.0;
end

function u_noise = compute_trimmed_2d_noise(cube_d, roi_mask)
% Edge-preserving local H0 pixel-neighbor dispersion:
% Samples strictly 1-pixel horizontal and vertical neighbor pairs inside roi_mask,
% and takes the 75%-88% quantile slice mean of squared differences. Drops the top
% 12% sharp urban edges while catching Gaussian, 25% impulse, and 20% stripe noise.
    [H, W, B] = size(cube_d);
    step = max(1, ceil(sqrt((H * W) / 40000)));
    rows_h = 1:step:H;
    cols_h = 1:step:(W - 1);
    rows_v = 1:step:(H - 1);
    cols_v = 1:step:W;

    if ~isempty(roi_mask)
        mask_h = roi_mask(rows_h, cols_h) & roi_mask(rows_h, cols_h + 1);
        mask_v = roi_mask(rows_v, cols_v) & roi_mask(rows_v + 1, cols_v);
    else
        s_h1 = any(abs(cube_d(rows_h, cols_h, :)) > 1e-12, 3);
        s_h2 = any(abs(cube_d(rows_h, cols_h + 1, :)) > 1e-12, 3);
        s_v1 = any(abs(cube_d(rows_v, cols_v, :)) > 1e-12, 3);
        s_v2 = any(abs(cube_d(rows_v + 1, cols_v, :)) > 1e-12, 3);
        mask_h = s_h1 & s_h2;
        mask_v = s_v1 & s_v2;
    end
    if nnz(mask_h) < 20, mask_h = true(numel(rows_h), numel(cols_h)); end
    if nnz(mask_v) < 20, mask_v = true(numel(rows_v), numel(cols_v)); end

    u_noise = zeros(B, 1);
    for b = 1:B
        dh2 = (cube_d(rows_h, cols_h + 1, b) - cube_d(rows_h, cols_h, b)) .^ 2;
        dv2 = (cube_d(rows_v + 1, cols_v, b) - cube_d(rows_v, cols_v, b)) .^ 2;

        vh = sort(dh2(mask_h));
        vv = sort(dv2(mask_v));
        ih1 = max(1, round(0.75 * numel(vh)));
        ih2 = max(ih1, round(0.88 * numel(vh)));
        iv1 = max(1, round(0.75 * numel(vv)));
        iv2 = max(iv1, round(0.88 * numel(vv)));
        u_noise(b) = max(mean(vh(ih1:ih2)), mean(vv(iv1:iv2)));
    end
end
