function [selected_bands, w_opt, history] = pphbs_select(X, k, opts)
% PPHBS_SELECT Persistence-Preserving Hyperspectral Band Selection (PP-HBS).
%
%   [selected_bands, w_opt, history] = pphbs_select(X, k, opts)
%
%   Stage 1: Entropic Mirror Descent on the probability simplex Delta^{B-1}
%            minimizing normalized squared 2-Wasserstein distortion on H0 + H1
%            (with optional adaptive H1 loop weighting), unsupervised split-half
%            intra-superpixel H0 noise dispersion, and Gini sparsity.
%
%   Stage 2: Discrete top-k extraction + greedy topological swap refinement.
%
%   Optional ablation switches in opts:
%     .scale_normalize (default: true)  - RMS metric normalization d_w / s(w)
%     .compute_h1      (default: true)  - Include H1 loop persistence
%     .adaptive_h1     (default: true)  - Scale lambda1 by sqrt(E1 / (0.04*E0))
%     .use_stage2      (default: true)  - Run Stage 2 discrete swap refinement
%     .lambda_intra    (default: 2.0)   - Set 0 to ablate noise filter

    if nargin < 3, opts = struct(); end
    lambda1         = get_opt(opts, 'lambda1', 1.0);
    lambda_intra    = get_opt(opts, 'lambda_intra', 0.08);
    lambda_sp       = get_opt(opts, 'lambda_sp', 0.20);
    max_iter        = get_opt(opts, 'max_iter', 30);
    lr              = get_opt(opts, 'lr', 0.85);
    compute_h1      = get_opt(opts, 'compute_h1', true);
    adaptive_h1     = get_opt(opts, 'adaptive_h1', true);
    scale_normalize = get_opt(opts, 'scale_normalize', true);
    use_stage2      = get_opt(opts, 'use_stage2', true);
    max_radius      = get_opt(opts, 'max_radius', Inf);
    min_gap         = get_opt(opts, 'min_gap', 2);
    refine_swaps    = get_opt(opts, 'refine_swaps', 1);
    seed            = get_opt(opts, 'seed', 42);
    verbose         = get_opt(opts, 'verbose', true);
    X_half1         = get_opt(opts, 'X_half1', []);
    X_half2         = get_opt(opts, 'X_half2', []);
    u_noise_in      = get_opt(opts, 'u_noise', []);

    [n_pts, B] = size(X);
    band_v = max((2.0 * n_pts / max(n_pts - 1, 1)) * var(X, 1, 1)', 1e-12);

    % Unsupervised local H0 noise energy per band (prefers 2D trimmed neighbor energy)
    has_noise_est = false;
    if ~isempty(u_noise_in) && lambda_intra > 0
        u_noise = u_noise_in(:);
        snr_est = band_v ./ (u_noise + 1e-6 * mean(band_v));
        has_noise_est = true;
    elseif ~isempty(X_half1) && ~isempty(X_half2) && lambda_intra > 0
        u_noise = mean((X_half1 - X_half2) .^ 2, 1)';
        snr_est = band_v ./ (u_noise + 1e-8 * mean(band_v));
        has_noise_est = true;
    else
        u_noise = zeros(B, 1);
        snr_est = band_v;
    end

    if has_noise_est
        med_snr = max(median(snr_est), 1e-12);
        clean_mask = (snr_est >= 0.11 * med_snr);
        if sum(clean_mask) < k
            [~, snr_all_ord] = sort(snr_est, 'descend');
            clean_mask = false(B, 1);
            clean_mask(snr_all_ord(1:min(B, max(k, ceil(0.5 * B))))) = true;
        end
        % Reference manifold weight is UNIFORM over clean bands (zero on corrupted bands)
        w_ref = double(clean_mask) / sum(clean_mask);
    else
        clean_mask = true(B, 1);
        w_ref = ones(B, 1) / B;
    end

    % Compute clean reference persistence diagrams D0(w_ref), D1(w_ref)
    [dgm0_ref, dgm1_ref, info_ref] = compute_vr_persistence_z2(X, w_ref, max_radius, compute_h1, scale_normalize);
    D_ref = info_ref.D;
    max_eps = max(D_ref(:));
    grid_eps = linspace(0, max_eps, 100);

    scale0 = max(0.5 * sum((dgm0_ref(:, 2) - dgm0_ref(:, 1)) .^ 2), 1e-8);
    if compute_h1 && ~isempty(dgm1_ref)
        scale1_raw = 0.5 * sum((dgm1_ref(:, 2) - dgm1_ref(:, 1)) .^ 2);
        scale1 = max(scale1_raw, 0.15 * scale0);
    else
        scale1_raw = 0.0;
        scale1 = scale0;
    end

    % Adaptive H1 weighting based on intrinsic loop-to-cluster energy ratio E1 / E0
    if compute_h1 && adaptive_h1
        loop_ratio = scale1_raw / max(scale0, 1e-12);
        lambda1_eff = lambda1 * min(1.5, max(0.15, sqrt(loop_ratio / 0.03)));
    elseif compute_h1
        lambda1_eff = lambda1;
    else
        lambda1_eff = 0.0;
    end

    ref = struct();
    ref.w_ref = w_ref;
    ref.D_ref = D_ref;
    ref.dgm0_ref = dgm0_ref;
    ref.dgm1_ref = dgm1_ref;
    ref.grid_eps = grid_eps;
    ref.b0_ref = compute_betti_curve(dgm0_ref, grid_eps, true);
    ref.b1_ref = compute_betti_curve(dgm1_ref, grid_eps, false);
    ref.u_noise = u_noise;
    ref.band_v = band_v;
    ref.lambda_intra = lambda_intra;
    ref.scale_normalize = scale_normalize;
    ref.lambda1_eff = lambda1_eff;

    rng(seed);
    w = project_simplex(w_ref + (0.04 / B) * randn(B, 1));
    w = max(w .* double(clean_mask), 1e-8);
    w = w / sum(w);

    best_loss = Inf;
    w_best = w;

    loss_hist = zeros(max_iter, 1);
    w2_h0_hist = zeros(max_iter, 1);
    w2_h1_hist = zeros(max_iter, 1);
    gini_hist = zeros(max_iter, 1);

    for iter = 1:max_iter
        [dgm0, dgm1, info] = compute_vr_persistence_z2(X, w, max_radius, compute_h1, scale_normalize);
        [w2_h0_sq, g_dgm0] = wasserstein_diagram_dist(dgm0, dgm0_ref);
        if compute_h1
            [w2_h1_sq, g_dgm1] = wasserstein_diagram_dist(dgm1, dgm1_ref);
        else
            w2_h1_sq = 0.0;
            g_dgm1 = zeros(0, 2);
        end

        rel0 = w2_h0_sq / scale0;
        rel1 = w2_h1_sq / scale1;
        wu = w' * u_noise;
        wv = max(w' * band_v, 1e-12);
        intra_ratio = wu / wv;
        gini = 1.0 - sum(w .^ 2);

        total_loss = rel0 + lambda1_eff * rel1 + lambda_intra * intra_ratio + lambda_sp * gini;

        loss_hist(iter) = total_loss;
        w2_h0_hist(iter) = sqrt(max(w2_h0_sq, 0));
        w2_h1_hist(iter) = sqrt(max(w2_h1_sq, 0));
        gini_hist(iter) = gini;

        if total_loss < best_loss && iter >= 5
            best_loss = total_loss;
            w_best = w;
        end

        g_w = zeros(B, 1);
        if scale_normalize
            inv_2s2 = 1.0 / (2.0 * max(info.scale ^ 2, 1e-12));
        else
            inv_2s2 = 1.0;
        end

        for m = 1:size(dgm0, 1)
            gd = g_dgm0(m, 2) / scale0;
            if abs(gd) > 1e-14
                u = info.h0_death_edges(m, 1);
                v = info.h0_death_edges(m, 2);
                d_val = max(info.D(u, v), 1e-8);
                diff2 = ((X(u, :) - X(v, :)) .^ 2)';
                if scale_normalize
                    g_w = g_w + gd * inv_2s2 * (diff2 / d_val - d_val * band_v);
                else
                    g_w = g_w + gd * (diff2 / (2.0 * d_val));
                end
            end
        end

        if compute_h1 && lambda1_eff > 0
            for m = 1:size(dgm1, 1)
                gb = (lambda1_eff * g_dgm1(m, 1)) / scale1;
                gd = (lambda1_eff * g_dgm1(m, 2)) / scale1;
                if abs(gb) > 1e-14
                    ub = info.h1_birth_edges(m, 1);
                    vb = info.h1_birth_edges(m, 2);
                    db_val = max(info.D(ub, vb), 1e-8);
                    diff2_b = ((X(ub, :) - X(vb, :)) .^ 2)';
                    if scale_normalize
                        g_w = g_w + gb * inv_2s2 * (diff2_b / db_val - db_val * band_v);
                    else
                        g_w = g_w + gb * (diff2_b / (2.0 * db_val));
                    end
                end
                if abs(gd) > 1e-14
                    ud = info.h1_death_edges(m, 1);
                    vd = info.h1_death_edges(m, 2);
                    dd_val = max(info.D(ud, vd), 1e-8);
                    diff2_d = ((X(ud, :) - X(vd, :)) .^ 2)';
                    if scale_normalize
                        g_w = g_w + gd * inv_2s2 * (diff2_d / dd_val - dd_val * band_v);
                    else
                        g_w = g_w + gd * (diff2_d / (2.0 * dd_val));
                    end
                end
            end
        end

        if lambda_intra > 0
            g_intra = (u_noise * wv - band_v * wu) / (wv ^ 2);
            g_w = g_w + lambda_intra * g_intra;
        end
        g_w = g_w - 2.0 * lambda_sp * w;

        g_scale = max(max(abs(g_w)), 1e-12);
        g_tilde = g_w / g_scale;
        eta = lr / (1.0 + 0.03 * iter);
        log_w = log(max(w, 1e-12)) - eta * g_tilde;
        log_w = log_w - max(log_w);
        w_new = exp(log_w);
        w = w_new / sum(w_new);

        if verbose && (iter == 1 || mod(iter, 15) == 0 || iter == max_iter)
            fprintf('  [PP-HBS Stage 1] Iter %3d/%d | Loss: %.4f | W2(H0): %.4f | W2(H1): %.4f | Intra: %.4f\n', ...
                iter, max_iter, total_loss, w2_h0_hist(iter), w2_h1_hist(iter), intra_ratio);
        end
    end

    if sum(w_best > 1e-3) >= k && loss_hist(end) > best_loss
        w_opt = w_best;
    else
        w_opt = w;
    end

    % Apply clean_mask gate before Stage 2 extraction
    if has_noise_est
        w_extract = w_opt .* double(clean_mask);
        if sum(w_extract) <= 0, w_extract = w_opt; end
    else
        w_extract = w_opt;
    end

    selected_bands = extract_top_k_spaced(w_extract, k, min_gap);

    if use_stage2 && refine_swaps > 0
        cur_obj = eval_subset_obj(X, selected_bands, ref, scale0, scale1, lambda1_eff, lambda_intra, max_radius, compute_h1, scale_normalize);
        [~, ranked] = sort(w_extract, 'descend');
        % Restrict discrete swap candidates strictly to Stage 1 learned top-2.5k support in clean_mask
        pool_size = min(B, round(2.5 * k));
        candidates = ranked(1:pool_size)';
        if has_noise_est
            candidates = candidates(clean_mask(candidates));
        end

        for pass = 1:refine_swaps
            improved = false;
            for pos = 1:k
                b_old = selected_bands(pos);
                other = selected_bands([1:(pos-1), (pos+1):k]);
                valid_c = [];
                for c_idx = 1:numel(candidates)
                    b_new = candidates(c_idx);
                    if any(selected_bands == b_new), continue; end
                    if min_gap > 1 && any(abs(other - b_new) < min_gap), continue; end
                    valid_c(end + 1) = b_new; %#ok<AGROW>
                end
                if isempty(valid_c), continue; end

                if compute_h1 && numel(valid_c) > 6
                    fast_scores = zeros(size(valid_c));
                    for c_idx = 1:numel(valid_c)
                        trial = selected_bands;
                        trial(pos) = valid_c(c_idx);
                        fast_scores(c_idx) = eval_subset_obj(X, trial, ref, scale0, scale1, 0.0, lambda_intra, max_radius, false, scale_normalize);
                    end
                    [~, f_ord] = sort(fast_scores, 'ascend');
                    check_c = valid_c(f_ord(1:min(6, numel(f_ord))));
                else
                    check_c = valid_c;
                end

                best_b = b_old;
                best_obj = cur_obj;
                for c_idx = 1:numel(check_c)
                    trial = selected_bands;
                    trial(pos) = check_c(c_idx);
                    obj = eval_subset_obj(X, trial, ref, scale0, scale1, lambda1_eff, lambda_intra, max_radius, compute_h1, scale_normalize);
                    if obj < best_obj - 1e-9
                        best_obj = obj;
                        best_b = check_c(c_idx);
                    end
                end
                if best_b ~= b_old
                    selected_bands(pos) = best_b;
                    cur_obj = best_obj;
                    improved = true;
                end
            end
            if ~improved
                break;
            end
        end
    end

    selected_bands = sort(selected_bands);
    final_eval = evaluate_band_subset_topology(X, selected_bands, ref, max_radius, compute_h1);

    history = struct();
    history.ref = ref;
    history.loss = loss_hist;
    history.w2_h0 = w2_h0_hist;
    history.w2_h1 = w2_h1_hist;
    history.gini = gini_hist;
    history.lambda1_eff = lambda1_eff;
    history.final_metrics = final_eval;
end

function obj = eval_subset_obj(X, S, ref, scale0, scale1, lambda1_eff, lambda_intra, max_radius, compute_h1, scale_normalize)
    B = size(X, 2);
    w_sub = zeros(B, 1);
    w_sub(S) = 1.0 / numel(S);
    [dgm0, dgm1, ~] = compute_vr_persistence_z2(X, w_sub, max_radius, compute_h1, scale_normalize);
    w2_h0_sq = wasserstein_diagram_dist(dgm0, ref.dgm0_ref);
    if compute_h1
        w2_h1_sq = wasserstein_diagram_dist(dgm1, ref.dgm1_ref);
    else
        w2_h1_sq = 0.0;
    end
    intra_ratio = (w_sub' * ref.u_noise) / max(w_sub' * ref.band_v, 1e-12);
    obj = w2_h0_sq / scale0 + lambda1_eff * (w2_h1_sq / scale1) + lambda_intra * intra_ratio;
end

function sel = extract_top_k_spaced(w, k, min_gap)
    [~, order] = sort(w, 'descend');
    sel = zeros(1, k);
    cnt = 0;
    for i = 1:numel(order)
        b = order(i);
        if cnt == 0 || all(abs(sel(1:cnt) - b) >= min_gap)
            cnt = cnt + 1;
            sel(cnt) = b;
            if cnt == k, break; end
        end
    end
    if cnt < k
        for i = 1:numel(order)
            b = order(i);
            if ~any(sel(1:cnt) == b)
                cnt = cnt + 1;
                sel(cnt) = b;
                if cnt == k, break; end
            end
        end
    end
    sel = sort(sel);
end

function val = get_opt(s, name, default_val)
    if isfield(s, name) && ~isempty(s.(name))
        val = s.(name);
    else
        val = default_val;
    end
end
