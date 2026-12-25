%% RUN_ROUND2_REVISION_SUITE
%  Generates all experimental evidence requested in Round 2 IEEE GRSL Review:
%    Module 1 (Item 3 & 4): Exact 5-seed paired differences (Salinas + all 4 scenes)
%                           and numerical filtration stability delta bounds.
%    Module 2 (Item 1):     Decisive controlled ablation on Indian Pines & PaviaU
%                           (clean 0% & corrupted 20%) holding landmarks, mask M,
%                           spacing, candidate budget (2.5k), and swap policy fixed:
%                           DistMat-Norm vs H0-Only vs H0+H1 (PP-HBS) vs Screened-Uniform.
%    Module 3 (Item 2):     5 independent mixed-noise corruption draws (shared locations
%                           & noise across all methods), mask M recall/false-rejects,
%                           and post-hoc boundary-vs-interior edge-immunity evaluation.
%    Module 4 (Item 5):     Strict common 5,000-pixel sample comparison (PP-HBS 5k vs IVFS)
%                           and unified warm-up timing benchmark across all 10 selectors.
%    Module 5 (Item 6):     Uniform low-sample sensitivity (2%-15% on Indian Pines)
%                           for Fig. 2 legend completeness.

clear; clc; close all;
rng(2026);

datasets_cfg = {
    'Indian Pines',     fullfile('datasets', 'Indian Pines', 'Indian_pines.mat'),  'indian_pines_corrected', fullfile('datasets', 'Indian Pines', 'Indian_pines_gt.mat'),  'indian_pines_gt',  0.10, 34;
    'Salinas',          fullfile('datasets', 'Salinas', 'Salinas.mat'),            'salinas_corrected',      fullfile('datasets', 'Salinas', 'Salinas_gt.mat'),            'salinas_gt',       0.05, 34;
    'Pavia University', fullfile('datasets', 'Pavia', 'PaviaU.mat'),               'paviaU',                 fullfile('datasets', 'Pavia', 'PaviaU_gt.mat'),               'paviaU_gt',        0.05, 34;
    'Pavia Centre',     fullfile('datasets', 'Pavia Centre', 'Pavia.mat'),         'pavia',                  fullfile('datasets', 'Pavia Centre', 'Pavia_gt.mat'),         'pavia_gt',         0.02, 34;
};

seeds_5 = [2026, 2027, 2028, 2029, 2030];
seeds_3 = [2026, 2027, 2028];
box_c   = 50;
k_main  = 15;

%% ========================================================================
%  MODULE 1: Exact Paired Differences (Item 3) & Stability Bounds (Item 4)
%  ========================================================================
fprintf('====================================================================================================\n');
fprintf(' MODULE 1: 5-Split Paired Differences (PP-HBS vs IVFS) & Filtration Stability Bounds\n');
fprintf('====================================================================================================\n');
load('journal_suite_results.mat');

paired_stats = struct();
for d_idx = 1:4
    r = part1(d_idx).results;
    pph = r(2);
    ivf = r(3);
    diffs = pph.svm.oas - ivf.svm.oas;
    m_d = mean(diffs);
    sd_d = std(diffs);
    t_val = m_d * sqrt(numel(diffs)) / max(sd_d, 1e-12);

    paired_stats(d_idx).dataset = part1(d_idx).name;
    paired_stats(d_idx).oa_pphbs = pph.svm.oas;
    paired_stats(d_idx).oa_ivfs = ivf.svm.oas;
    paired_stats(d_idx).diffs = diffs;
    paired_stats(d_idx).mean_diff = m_d;
    paired_stats(d_idx).sd_diff = sd_d;
    paired_stats(d_idx).t_stat = t_val;
    paired_stats(d_idx).delta_pphbs = pph.gh;
    paired_stats(d_idx).delta_ivfs = ivf.gh;

    fprintf('  %-16s | Diffs: [%s] | Mean=%+.2f pp | SD=%.2f | t=%.2f | delta(PP)=%.4f, delta(IVFS)=%.4f\n', ...
        part1(d_idx).name, sprintf('%+.2f ', diffs), m_d, sd_d, t_val, pph.gh, ivf.gh);
end

%% ========================================================================
%  MODULE 2: Decisive Controlled Ablation (Item 1)
%  ========================================================================
fprintf('\n====================================================================================================\n');
fprintf(' MODULE 2: Controlled Comparison Holding Landmarks, Mask M, Spacing, Budget & Swaps Fixed (k=%d)\n', k_main);
fprintf('====================================================================================================\n');

ctrl_datasets = [1, 3]; % Indian Pines & Pavia University
ctrl_names    = {'DistMat-Norm', 'H0-Only (Screened)', 'H0+H1 (PP-HBS)', 'Uniform (Screened)'};
ctrl_res      = struct();

for s_i = 1:numel(ctrl_datasets)
    d_idx = ctrl_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube_orig = double(S1.(datasets_cfg{d_idx, 3}));
    gt        = double(S2.(datasets_cfg{d_idx, 5}));
    cube_orig = (cube_orig - min(cube_orig(:))) / max(max(cube_orig(:)) - min(cube_orig(:)), 1e-12);
    [H, W, B] = size(cube_orig);
    tr_ratio  = datasets_cfg{d_idx, 6};
    n_land    = datasets_cfg{d_idx, 7};
    mg        = max(2, floor(B / (3 * k_main)));

    for cond_i = 1:2 % 1 = Clean 0%, 2 = Corrupted 20%
        if cond_i == 1
            cube_cur = cube_orig;
            bad_bands = [];
            cond_label = 'Clean (0% noise)';
            eval_seeds = seeds_5;
        else
            [cube_cur, bad_bands] = inject_mixed_band_noise(cube_orig, 0.20, 1000 * s_i + 201);
            cond_label = sprintf('Corrupted (20%% noise, %d bad)', numel(bad_bands));
            eval_seeds = seeds_3;
        end

        % Fixed shared landmarks, noise vector, clean mask M, and reference
        [X_c, ~, X_h1, X_h2, u_noise_2d] = extract_spatial_landmarks(cube_cur, [], n_land, 0.05, true);
        X_all = reshape(cube_cur, H * W, B);

        opts_base = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
            'lr', 0.85, 'scale_normalize', true, 'use_stage2', true, 'min_gap', mg, ...
            'refine_swaps', 1, 'X_half1', X_h1, 'X_half2', X_h2, 'u_noise', u_noise_2d, 'verbose', false);

        % 1. Normalized pairwise distance matrix loss (fixed X, M, u, mg, pool, swaps)
        [S_dm, ~, hist_dm] = run_distmat_controlled(X_c, k_main, opts_base);
        % 2. Normalized H0 alone (fixed X, M, u, mg, pool, swaps)
        opts_h0 = opts_base; opts_h0.compute_h1 = false; opts_h0.adaptive_h1 = false;
        [S_h0, ~, hist_h0] = pphbs_select(X_c, k_main, opts_h0);
        % 3. Normalized H0 + Adaptive H1 (Full PP-HBS)
        opts_full = opts_base; opts_full.compute_h1 = true; opts_full.adaptive_h1 = true;
        [S_full, ~, hist_full] = pphbs_select(X_c, k_main, opts_full);
        % 4. Screened Uniform over identical clean mask M
        clean_mask = hist_full.ref.w_ref > 0;
        clean_idx = find(clean_mask);
        S_unif_scr = clean_idx(round(linspace(1, numel(clean_idx), k_main)))';

        S_list = {S_dm, S_h0, S_full, S_unif_scr};
        fprintf('\n>>> %s [%s] | |M|=%d clean bands:\n', d_name, cond_label, numel(clean_idx));
        fprintf('    %-18s | %7s | %7s | %7s | %-5s | %-13s | Selected Bands\n', ...
            'Variant', 'W2(H0)', 'W2(H1)', 'Delta', 'Clean', 'SVM OA (%)');
        fprintf('    -----------------------------------------------------------------------------------------------------\n');
        for m = 1:4
            S_cur = S_list{m};
            topo_m = evaluate_band_subset_topology(X_c, S_cur, hist_full.ref, Inf, true);
            svm_m  = eval_svm_hsi(X_all, gt(:), S_cur, tr_ratio, eval_seeds, box_c);
            n_clean_sel = k_main - sum(ismember(S_cur, bad_bands));

            ctrl_res(s_i, cond_i, m).dataset    = d_name;
            ctrl_res(s_i, cond_i, m).condition  = cond_label;
            ctrl_res(s_i, cond_i, m).method     = ctrl_names{m};
            ctrl_res(s_i, cond_i, m).bands      = S_cur;
            ctrl_res(s_i, cond_i, m).w2_h0      = topo_m.w2_h0;
            ctrl_res(s_i, cond_i, m).w2_h1      = topo_m.w2_h1;
            ctrl_res(s_i, cond_i, m).delta      = topo_m.gh_bound;
            ctrl_res(s_i, cond_i, m).oa_mean    = svm_m.oa_mean;
            ctrl_res(s_i, cond_i, m).oa_std     = svm_m.oa_std;
            ctrl_res(s_i, cond_i, m).aa_mean    = svm_m.aa_mean;
            ctrl_res(s_i, cond_i, m).n_clean    = n_clean_sel;
            ctrl_res(s_i, cond_i, m).m_size     = numel(clean_idx);

            fprintf('    %-18s | %7.4f | %7.4f | %7.4f | %2d/15 | %6.2f +- %4.2f | [%s]\n', ...
                ctrl_names{m}, topo_m.w2_h0, topo_m.w2_h1, topo_m.gh_bound, n_clean_sel, ...
                svm_m.oa_mean, svm_m.oa_std, num2str(S_cur));
        end
    end
    clear cube_orig cube_cur X_all S1 S2;
end

%% ========================================================================
%  MODULE 3: Multi-Draw Noise Stress Test & Edge-Immunity Evaluation (Item 2)
%  ========================================================================
fprintf('\n====================================================================================================\n');
fprintf(' MODULE 3A: 5-Draw Independent Mixed-Noise Stress Test (Shared Draws Across Methods, k=%d)\n', k_main);
fprintf('====================================================================================================\n');

n_draws = 5;
corrupt_fracs = [0.10, 0.20];
stress_methods = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA'};

multidraw_oa        = zeros(numel(ctrl_datasets), numel(corrupt_fracs), n_draws, numel(stress_methods));
multidraw_clean_cnt = zeros(numel(ctrl_datasets), numel(corrupt_fracs), n_draws, numel(stress_methods));
mask_confusion      = zeros(numel(ctrl_datasets), numel(corrupt_fracs), n_draws, 5); % [true_clean, tp_clean, fn_clean, fp_bad, tn_bad]

for s_i = 1:numel(ctrl_datasets)
    d_idx = ctrl_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube_orig = double(S1.(datasets_cfg{d_idx, 3}));
    gt        = double(S2.(datasets_cfg{d_idx, 5}));
    cube_orig = (cube_orig - min(cube_orig(:))) / max(max(cube_orig(:)) - min(cube_orig(:)), 1e-12);
    [H, W, B] = size(cube_orig);
    tr_ratio  = datasets_cfg{d_idx, 6};
    n_land    = datasets_cfg{d_idx, 7};
    mg        = max(2, floor(B / (3 * k_main)));

    fprintf('\n>>> Multi-Draw Corruption on %s:\n', d_name);
    for f_i = 1:numel(corrupt_fracs)
        frac = corrupt_fracs(f_i);
        for dr = 1:n_draws
            draw_seed = 1000 * s_i + 100 * f_i + dr;
            [cube_c, bad_bands] = inject_mixed_band_noise(cube_orig, frac, draw_seed);
            is_bad = false(B, 1); is_bad(bad_bands) = true;
            is_true_clean = ~is_bad;

            % Completely refit ALL unsupervised preprocessing on cube_c
            [Xc_c, ~, Xh1_c, Xh2_c, un_c] = extract_spatial_landmarks(cube_c, [], n_land, 0.05, true);
            X_all_c = reshape(cube_c, H * W, B);
            nz_idx = find(any(abs(cube_c) > 1e-12, 3));
            if isempty(nz_idx), nz_idx = (1:(H * W))'; end
            rng(400 + 100 * s_i + 10 * f_i + dr);
            X_samp_c = X_all_c(nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx)))), :);

            opts_c = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
                'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
                'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
                'X_half1', Xh1_c, 'X_half2', Xh2_c, 'u_noise', un_c, 'verbose', false);
            [S_pphbs_c, ~, hist_c] = pphbs_select(Xc_c, k_main, opts_c);

            M_c = hist_c.ref.w_ref > 0;
            tp_c = sum(M_c & is_true_clean);
            fn_c = sum(~M_c & is_true_clean);
            fp_b = sum(M_c & is_bad);
            tn_b = sum(~M_c & is_bad);
            mask_confusion(s_i, f_i, dr, :) = [sum(is_true_clean), tp_c, fn_c, fp_b, tn_b];

            for mi = 1:numel(stress_methods)
                if mi == 1
                    S_cur = S_pphbs_c;
                else
                    S_cur = sota_hbs_baselines(stress_methods{mi}, X_samp_c, k_main, cube_c);
                end
                n_bad_sel = sum(ismember(S_cur, bad_bands));
                multidraw_clean_cnt(s_i, f_i, dr, mi) = k_main - n_bad_sel;
                svm_c = eval_svm_hsi(X_all_c, gt(:), S_cur, tr_ratio, seeds_3, box_c);
                multidraw_oa(s_i, f_i, dr, mi) = svm_c.oa_mean;
            end
        end

        mc = squeeze(mask_confusion(s_i, f_i, :, :));
        fprintf('  %.0f%% Corruption | Mask M mean [TrueClean=%d | TP=%.1f (%.1f%%), FN=%.1f, FP_bad=%.1f, TN_bad=%.1f]\n', ...
            frac * 100, round(mean(mc(:,1))), mean(mc(:,2)), 100 * mean(mc(:,2)) / mean(mc(:,1)), ...
            mean(mc(:,3)), mean(mc(:,4)), mean(mc(:,5)));
        for mi = 1:numel(stress_methods)
            oas_d = squeeze(multidraw_oa(s_i, f_i, :, mi));
            cc_d  = squeeze(multidraw_clean_cnt(s_i, f_i, :, mi));
            fprintf('    %-10s | Clean/15: %.2f +- %.2f [min=%d, max=%d] | OA: %6.2f +- %4.2f%% [%.2f..%.2f]\n', ...
                stress_methods{mi}, mean(cc_d), std(cc_d), min(cc_d), max(cc_d), ...
                mean(oas_d), std(oas_d), min(oas_d), max(oas_d));
        end
    end
    clear cube_orig cube_c X_all_c S1 S2;
end

fprintf('\n====================================================================================================\n');
fprintf(' MODULE 3B: Boundary-Specific Edge-Immunity Evaluation (Clean PaviaU & Indian Pines)\n');
fprintf('====================================================================================================\n');

boundary_res = struct();
for s_i = 1:numel(ctrl_datasets)
    d_idx = ctrl_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    gt   = double(S2.(datasets_cfg{d_idx, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio  = datasets_cfg{d_idx, 6};
    n_land    = datasets_cfg{d_idx, 7};
    mg        = max(2, floor(B / (3 * k_main)));

    % Post-hoc partition of labeled pixels into class-boundary vs homogeneous interior
    is_bnd = false(H, W);
    h_diff = (gt(:, 1:W-1) > 0) & (gt(:, 2:W) > 0) & (gt(:, 1:W-1) ~= gt(:, 2:W));
    v_diff = (gt(1:H-1, :) > 0) & (gt(2:H, :) > 0) & (gt(1:H-1, :) ~= gt(2:H, :));
    is_bnd(:, 1:W-1) = is_bnd(:, 1:W-1) | h_diff;
    is_bnd(:, 2:W)   = is_bnd(:, 2:W)   | h_diff;
    is_bnd(1:H-1, :) = is_bnd(1:H-1, :) | v_diff;
    is_bnd(2:H, :)   = is_bnd(2:H, :)   | v_diff;
    bnd_vec = is_bnd(:);

    % Quantify what fraction of sharp class-boundary neighbor diffs exceed q_0.88 cutoff
    nz_mask = any(abs(cube) > 1e-12, 3);
    step = max(1, ceil(sqrt((H * W) / 40000)));
    rows_h = 1:step:H; cols_h = 1:step:(W - 1);
    rows_v = 1:step:(H - 1); cols_v = 1:step:W;
    mask_h = nz_mask(rows_h, cols_h) & nz_mask(rows_h, cols_h + 1);
    mask_v = nz_mask(rows_v, cols_v) & nz_mask(rows_v + 1, cols_v);
    if nnz(mask_h) < 20, mask_h = true(numel(rows_h), numel(cols_h)); end
    if nnz(mask_v) < 20, mask_v = true(numel(rows_v), numel(cols_v)); end

    frac_bnd_exc = zeros(B, 1);
    ratio_untrim_trim = zeros(B, 1);
    u_untrim_2d = zeros(B, 1);
    X_all = reshape(cube, H * W, B);
    nz_idx = find(nz_mask(:));
    if numel(nz_idx) > 45000, fg_s = nz_idx(1:ceil(numel(nz_idx)/45000):numel(nz_idx)); else, fg_s = nz_idx; end
    b_std = std(X_all(fg_s, :), 0, 1); med_std = max(median(b_std), 1e-12); b_std(b_std < 1e-6 * med_std) = 1.0;

    for b = 1:B
        dh2 = (cube(rows_h, cols_h + 1, b) - cube(rows_h, cols_h, b)) .^ 2;
        dv2 = (cube(rows_v + 1, cols_v, b) - cube(rows_v, cols_v, b)) .^ 2;
        vh = sort(dh2(mask_h)); vv = sort(dv2(mask_v));
        qh88 = vh(max(1, round(0.88 * numel(vh))));
        qv88 = vv(max(1, round(0.88 * numel(vv))));
        ut = max(mean(vh(max(1,round(0.75*numel(vh))):max(1,round(0.88*numel(vh))))), ...
                 mean(vv(max(1,round(0.75*numel(vv))):max(1,round(0.88*numel(vv))))));
        uu = max(mean(vh), mean(vv));
        u_untrim_2d(b) = uu / (b_std(b) ^ 2);
        ratio_untrim_trim(b) = uu / max(ut, 1e-12);

        dh_bnd = (cube(:, 2:W, b) - cube(:, 1:W-1, b)) .^ 2;
        dv_bnd = (cube(2:H, :, b) - cube(1:H-1, :, b)) .^ 2;
        all_bnd_diffs = [dh_bnd(h_diff); dv_bnd(v_diff)];
        if ~isempty(all_bnd_diffs)
            frac_bnd_exc(b) = 0.5 * (mean(dh_bnd(h_diff) > qh88) + mean(dv_bnd(v_diff) > qv88));
        end
    end

    [Xc, ~, Xh1, Xh2, un_trim] = extract_spatial_landmarks(cube, [], n_land, 0.05, true);
    opts_trim = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
        'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
        'X_half1', Xh1, 'X_half2', Xh2, 'u_noise', un_trim, 'verbose', false);
    opts_untrim = opts_trim; opts_untrim.u_noise = u_untrim_2d;

    [S_trim, ~, ~]   = pphbs_select(Xc, k_main, opts_trim);
    [S_untrim, ~, ~] = pphbs_select(Xc, k_main, opts_untrim);

    rng(100 + d_idx);
    Xs = X_all(nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx)))), :);
    S_asps = sota_hbs_baselines('ASPS', Xs, k_main, cube);
    S_ivfs = sota_hbs_baselines('IVFS', Xs, k_main, cube);

    bnd_methods = {'PP-HBS (Trim q75-88)', 'PP-HBS (Untrimmed Mean)', 'ASPS (Laplacian)', 'IVFS'};
    bnd_sets = {S_trim, S_untrim, S_asps, S_ivfs};

    fprintf('\n>>> %s: Boundary px=%d (%.1f%% of labeled) | Sharp edge jumps > q88 excluded: %.1f%% (med untrim/trim=%.2fx)\n', ...
        d_name, nnz(bnd_vec), 100 * nnz(bnd_vec) / max(nnz(gt > 0), 1), 100 * median(frac_bnd_exc), median(ratio_untrim_trim));
    for m = 1:numel(bnd_methods)
        bs = eval_svm_hsi_boundary(X_all, gt(:), bnd_vec, bnd_sets{m}, tr_ratio, seeds_5, box_c);
        boundary_res(s_i, m).dataset = d_name;
        boundary_res(s_i, m).method = bnd_methods{m};
        boundary_res(s_i, m).bands = bnd_sets{m};
        boundary_res(s_i, m).oa_all = bs.oa_mean;
        boundary_res(s_i, m).oa_bnd = bs.bnd_mean;
        boundary_res(s_i, m).sd_bnd = bs.bnd_std;
        boundary_res(s_i, m).oa_int = bs.int_mean;
        boundary_res(s_i, m).sd_int = bs.int_std;
        boundary_res(s_i, m).med_edge_excl = 100 * median(frac_bnd_exc);
        boundary_res(s_i, m).med_inflate   = median(ratio_untrim_trim);
        fprintf('    %-25s | All OA: %5.2f%% | Boundary OA: %5.2f +- %4.2f%% | Interior OA: %5.2f +- %4.2f%%\n', ...
            bnd_methods{m}, bs.oa_mean, bs.bnd_mean, bs.bnd_std, bs.int_mean, bs.int_std);
    end
    clear cube X_all S1 S2;
end

%% ========================================================================
%  MODULE 4: Common-Sample (5,000 px) Comparison & Unified Warm-Up Timings (Item 5)
%  ========================================================================
fprintf('\n====================================================================================================\n');
fprintf(' MODULE 4A: Strictly Common 5,000-Pixel Sample Comparison (PP-HBS 5k vs IVFS, k=%d, 5-Seed SVM)\n', k_main);
fprintf('====================================================================================================\n');

common5k_res = struct();
for d_idx = 1:4
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    gt   = double(S2.(datasets_cfg{d_idx, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio  = datasets_cfg{d_idx, 6};
    n_land    = datasets_cfg{d_idx, 7};
    mg        = max(2, floor(B / (3 * k_main)));

    X_all = reshape(cube, H * W, B);
    nz_idx = find(any(abs(cube) > 1e-12, 3));
    if isempty(nz_idx), nz_idx = (1:(H * W))'; end
    rng(100 + d_idx);
    sub_nz = nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx))));
    X_sample = X_all(sub_nz, :);
    [rr_s, cc_s] = ind2sub([H, W], sub_nz);
    coords_s = [rr_s(:) / max(H, 1), cc_s(:) / max(W, 1)];

    % 1) IVFS on exact sub_nz
    S_ivfs_5k = sota_hbs_baselines('IVFS', X_sample, k_main, cube);
    % 2) PP-HBS on exact same sub_nz with spatial coordinates (5k, split-half intra noise)
    [Xc_5k_sp, ~, Xh1_sp, Xh2_sp] = landmarks_from_sample(X_sample, coords_s, n_land, 0.05);
    opts_5k_sp = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
        'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
        'X_half1', Xh1_sp, 'X_half2', Xh2_sp, 'verbose', false);
    [S_pp_5k_sp, ~, ~] = pphbs_select(Xc_5k_sp, k_main, opts_5k_sp);

    % 3) PP-HBS strictly unordered matrix X_sample (5k spectral only, alpha_sp=0)
    [Xc_5k_nos, ~, Xh1_nos, Xh2_nos] = landmarks_from_sample(X_sample, coords_s, n_land, 0.0);
    opts_5k_nos = opts_5k_sp; opts_5k_nos.X_half1 = Xh1_nos; opts_5k_nos.X_half2 = Xh2_nos;
    [S_pp_5k_nos, ~, ~] = pphbs_select(Xc_5k_nos, k_main, opts_5k_nos);

    r_ivfs   = eval_svm_hsi(X_all, gt(:), S_ivfs_5k, tr_ratio, seeds_5, box_c);
    r_pp_sp  = eval_svm_hsi(X_all, gt(:), S_pp_5k_sp, tr_ratio, seeds_5, box_c);
    r_pp_nos = eval_svm_hsi(X_all, gt(:), S_pp_5k_nos, tr_ratio, seeds_5, box_c);

    common5k_res(d_idx).dataset = d_name;
    common5k_res(d_idx).ivfs    = r_ivfs;
    common5k_res(d_idx).pp_5k_sp  = r_pp_sp;
    common5k_res(d_idx).pp_5k_nos = r_pp_nos;
    common5k_res(d_idx).S_ivfs    = S_ivfs_5k;
    common5k_res(d_idx).S_pp_sp   = S_pp_5k_sp;
    common5k_res(d_idx).S_pp_nos  = S_pp_5k_nos;

    fprintf('  %-16s | PP-HBS(5k,Sp): %6.2f+-%.2f | PP-HBS(5k,NoSp): %6.2f+-%.2f | IVFS(5k): %6.2f+-%.2f\n', ...
        d_name, r_pp_sp.oa_mean, r_pp_sp.oa_std, r_pp_nos.oa_mean, r_pp_nos.oa_std, r_ivfs.oa_mean, r_ivfs.oa_std);
    clear cube X_all S1 S2;
end

fprintf('\n====================================================================================================\n');
fprintf(' MODULE 4B: Unified Warm-Up Timing Benchmark Across All 10 Selectors & All 4 Scenes (3 Warm Runs)\n');
fprintf('====================================================================================================\n');

methods_timed = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};
warm_times_mean = zeros(4, numel(methods_timed));
warm_times_std  = zeros(4, numel(methods_timed));

for d_idx = 1:4
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    n_land = datasets_cfg{d_idx, 7};
    mg = max(2, floor(B / (3 * k_main)));

    X_all = reshape(cube, H * W, B);
    nz_idx = find(any(abs(cube) > 1e-12, 3));
    if isempty(nz_idx), nz_idx = (1:(H * W))'; end
    rng(100 + d_idx);
    X_sample = X_all(nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx)))), :);

    fprintf('\n>>> Warm Timings on %s:\n', d_name);
    for mi = 1:numel(methods_timed)
        mname = methods_timed{mi};
        ts = zeros(1, 3);
        for rep = 0:3 % rep==0 is throwaway warm-up
            t_s = tic;
            if strcmp(mname, 'PP-HBS')
                [Xc_w, ~, Xh1_w, Xh2_w, un_w] = extract_spatial_landmarks(cube, [], n_land, 0.05, true);
                opts_w = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
                    'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
                    'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
                    'X_half1', Xh1_w, 'X_half2', Xh2_w, 'u_noise', un_w, 'verbose', false);
                pphbs_select(Xc_w, k_main, opts_w);
            else
                sota_hbs_baselines(mname, X_sample, k_main, cube);
            end
            dt = toc(t_s);
            if rep >= 1, ts(rep) = dt; end
        end
        warm_times_mean(d_idx, mi) = mean(ts);
        warm_times_std(d_idx, mi)  = std(ts);
        fprintf('  %-10s : %7.4f +- %.4f s\n', mname, mean(ts), std(ts));
    end
    clear cube X_all S1;
end

%% ========================================================================
%  MODULE 5: Uniform Low-Sample Sensitivity on Indian Pines (Item 6 / Fig. 2)
%  ========================================================================
fprintf('\n====================================================================================================\n');
fprintf(' MODULE 5: Uniform Spacing Low-Training-Sample Sensitivity on Indian Pines\n');
fprintf('====================================================================================================\n');
S1 = load(datasets_cfg{1, 2}, datasets_cfg{1, 3});
S2 = load(datasets_cfg{1, 4}, datasets_cfg{1, 5});
cube_ip = double(S1.(datasets_cfg{1, 3}));
gt_ip   = double(S2.(datasets_cfg{1, 5}));
cube_ip = (cube_ip - min(cube_ip(:))) / max(max(cube_ip(:)) - min(cube_ip(:)), 1e-12);
[H_ip, W_ip, B_ip] = size(cube_ip);
X_all_ip = reshape(cube_ip, H_ip * W_ip, B_ip);
S_unif_ip = round(linspace(1, B_ip, k_main));
train_ratios_grid = [0.02, 0.05, 0.10, 0.15];
uniform_low_sample_oa = zeros(numel(train_ratios_grid), 1);
for ri = 1:numel(train_ratios_grid)
    svm_u = eval_svm_hsi(X_all_ip, gt_ip(:), S_unif_ip, train_ratios_grid(ri), seeds_3, box_c);
    uniform_low_sample_oa(ri) = svm_u.oa_mean;
    fprintf('  train=%.0f%% | Uniform: %.2f +- %.2f%%\n', train_ratios_grid(ri)*100, svm_u.oa_mean, svm_u.oa_std);
end

save('round2_revision_results.mat', 'paired_stats', 'ctrl_names', 'ctrl_res', ...
    'n_draws', 'corrupt_fracs', 'stress_methods', 'multidraw_oa', 'multidraw_clean_cnt', ...
    'mask_confusion', 'boundary_res', 'common5k_res', 'methods_timed', ...
    'warm_times_mean', 'warm_times_std', 'train_ratios_grid', 'uniform_low_sample_oa');

fprintf('\nSaved round2_revision_results.mat successfully.\n');

%% ===================== Helpers ==========================================
function [selected_bands, w_opt, history] = run_distmat_controlled(X, k, opts)
    [n_pts, B] = size(X);
    band_v = max((2.0 * n_pts / max(n_pts - 1, 1)) * var(X, 1, 1)', 1e-12);
    u_noise = opts.u_noise(:);
    snr_est = band_v ./ (u_noise + 1e-6 * mean(band_v));
    med_snr = max(median(snr_est), 1e-12);
    clean_mask = (snr_est >= 0.11 * med_snr);
    if sum(clean_mask) < k
        [~, ord_s] = sort(snr_est, 'descend');
        clean_mask = false(B, 1);
        clean_mask(ord_s(1:min(B, max(k, ceil(0.5 * B))))) = true;
    end
    w_ref = double(clean_mask) / sum(clean_mask);

    [U, V] = find(triu(true(n_pts), 1));
    lin_idx = sub2ind([n_pts, n_pts], U, V);
    [D_ref, ~] = comp_norm_dist(X, w_ref, band_v);
    d_ref_e = D_ref(lin_idx);
    denom_d = max(sum(d_ref_e .^ 2), 1e-12);

    rng(42);
    w = project_simplex(w_ref + (0.04 / B) * randn(B, 1));
    w = max(w .* double(clean_mask), 1e-8);
    w = w / sum(w);

    best_loss = Inf; w_best = w;
    loss_hist = zeros(opts.max_iter, 1);
    for iter = 1:opts.max_iter
        [D_w, s_w] = comp_norm_dist(X, w, band_v);
        d_e = D_w(lin_idx);
        diff_e = d_e - d_ref_e;
        dmat_loss = sum(diff_e .^ 2) / denom_d;
        wu = w' * u_noise;
        wv = max(w' * band_v, 1e-12);
        intra_ratio = wu / wv;
        gini = 1.0 - sum(w .^ 2);
        total_loss = dmat_loss + opts.lambda_intra * intra_ratio + opts.lambda_sp * gini;
        loss_hist(iter) = total_loss;
        if total_loss < best_loss && iter >= 5
            best_loss = total_loss; w_best = w;
        end

        inv_2s2 = 1.0 / (2.0 * max(s_w ^ 2, 1e-12));
        gd_e = (2.0 / denom_d) * diff_e;
        g_w = zeros(B, 1);
        for ei = 1:numel(lin_idx)
            u = U(ei); v = V(ei);
            d_val = max(d_e(ei), 1e-8);
            diff2 = ((X(u, :) - X(v, :)) .^ 2)';
            g_w = g_w + gd_e(ei) * inv_2s2 * (diff2 / d_val - d_val * band_v);
        end
        if opts.lambda_intra > 0
            g_w = g_w + opts.lambda_intra * ((u_noise * wv - band_v * wu) / (wv ^ 2));
        end
        g_w = g_w - 2.0 * opts.lambda_sp * w;

        g_scale = max(max(abs(g_w)), 1e-12);
        eta = opts.lr / (1.0 + 0.03 * iter);
        log_w = log(max(w, 1e-12)) - eta * (g_w / g_scale);
        log_w = log_w - max(log_w);
        w = exp(log_w); w = w / sum(w);
    end
    if sum(w_best > 1e-3) >= k && loss_hist(end) > best_loss, w_opt = w_best; else, w_opt = w; end
    w_extract = w_opt .* double(clean_mask);
    if sum(w_extract) <= 0, w_extract = w_opt; end

    [~, order] = sort(w_extract, 'descend');
    sel = zeros(1, k); cnt = 0;
    for i = 1:B
        b = order(i);
        if cnt == 0 || all(abs(sel(1:cnt) - b) >= opts.min_gap)
            cnt = cnt + 1; sel(cnt) = b; if cnt == k, break; end
        end
    end
    if cnt < k
        for i = 1:B
            b = order(i);
            if ~any(sel(1:cnt) == b), cnt = cnt + 1; sel(cnt) = b; if cnt == k, break; end, end
        end
    end
    selected_bands = sort(sel);

    % Stage 2 restricted top-2.5k greedy swap minimizing normalized DMat loss + intra
    cur_obj = eval_dm_obj(X, selected_bands, d_ref_e, lin_idx, denom_d, u_noise, band_v, opts.lambda_intra);
    [~, ranked] = sort(w_extract, 'descend');
    pool_size = min(B, round(2.5 * k));
    candidates = ranked(1:pool_size)';
    candidates = candidates(clean_mask(candidates));
    for pos = 1:k
        b_old = selected_bands(pos);
        other = selected_bands([1:(pos-1), (pos+1):k]);
        best_b = b_old; best_obj = cur_obj;
        for c_idx = 1:numel(candidates)
            b_new = candidates(c_idx);
            if any(selected_bands == b_new), continue; end
            if opts.min_gap > 1 && any(abs(other - b_new) < opts.min_gap), continue; end
            trial = selected_bands; trial(pos) = b_new;
            obj = eval_dm_obj(X, trial, d_ref_e, lin_idx, denom_d, u_noise, band_v, opts.lambda_intra);
            if obj < best_obj - 1e-9, best_obj = obj; best_b = b_new; end
        end
        if best_b ~= b_old, selected_bands(pos) = best_b; cur_obj = best_obj; end
    end
    selected_bands = sort(selected_bands);
    history = struct('w_ref', w_ref, 'clean_mask', clean_mask);
end

function [D, rms_s] = comp_norm_dist(X, w, band_v)
    n = size(X, 1);
    D2 = zeros(n, n);
    act = find(w > 1e-14);
    for idx = 1:numel(act)
        b = act(idx); xb = X(:, b);
        D2 = D2 + w(b) * ((xb - xb') .^ 2);
    end
    rms_s = sqrt(max(w' * band_v, 1e-14));
    D = sqrt(max(D2, 0)) / rms_s;
end

function obj = eval_dm_obj(X, S, d_ref_e, lin_idx, denom_d, u_noise, band_v, lambda_intra)
    B = size(X, 2);
    w_s = zeros(B, 1); w_s(S) = 1.0 / numel(S);
    [D_s, ~] = comp_norm_dist(X, w_s, band_v);
    d_e = D_s(lin_idx);
    obj = sum((d_e - d_ref_e) .^ 2) / denom_d + lambda_intra * ((w_s' * u_noise) / max(w_s' * band_v, 1e-12));
end

function bs = eval_svm_hsi_boundary(X_all, y, bnd_vec, S, train_ratio, seeds, box_c)
    X_sub = X_all(:, S);
    classes = unique(y(y > 0));
    nc = numel(classes);
    n_seeds = numel(seeds);
    oas = zeros(n_seeds, 1); bnd_oas = zeros(n_seeds, 1); int_oas = zeros(n_seeds, 1);
    t_svm = templateSVM('KernelFunction', 'rbf', 'Standardize', true, 'KernelScale', 'auto', 'BoxConstraint', box_c);
    for s_i = 1:n_seeds
        rng(seeds(s_i));
        tr_idx = []; te_idx = [];
        for c_i = 1:nc
            idx_c = find(y == classes(c_i));
            perm = idx_c(randperm(numel(idx_c)));
            n_tr = max(3, round(train_ratio * numel(perm)));
            tr_idx = [tr_idx; perm(1:n_tr)]; %#ok<AGROW>
            te_idx = [te_idx; perm((n_tr+1):end)]; %#ok<AGROW>
        end
        mdl = fitcecoc(X_sub(tr_idx, :), y(tr_idx), 'Learners', t_svm, 'Coding', 'onevsone', 'Verbose', 0);
        yp = predict(mdl, X_sub(te_idx, :));
        yt = y(te_idx);
        is_b = bnd_vec(te_idx);
        oas(s_i) = 100 * mean(yp == yt);
        bnd_oas(s_i) = 100 * mean(yp(is_b) == yt(is_b));
        int_oas(s_i) = 100 * mean(yp(~is_b) == yt(~is_b));
    end
    bs = struct('oa_mean', mean(oas), 'bnd_mean', mean(bnd_oas), 'bnd_std', std(bnd_oas), ...
                'int_mean', mean(int_oas), 'int_std', std(int_oas));
end

function [X_clean, land_labels, X_half1, X_half2] = landmarks_from_sample(X_samp, coords_norm, n_landmarks, spatial_weight)
% Deterministic k-means++ landmarks computed ONLY on a shared pixel sample (no full cube access)
    [n_fg, B] = size(X_samp);
    b_mean = mean(X_samp, 1);
    b_std = std(X_samp, 0, 1);
    med_std = max(median(b_std), 1e-12);
    b_std(b_std < 1e-6 * med_std) = 1.0;
    X_fg = (X_samp - b_mean) ./ b_std;

    Xs = sort(X_fg, 1);
    q1 = Xs(max(1, round(0.25 * n_fg)), :);
    q3 = Xs(min(n_fg, round(0.75 * n_fg)), :);
    iqr_s = q3 - q1; iqr_s(iqr_s < 1e-8) = 1.0;
    X_scaled = (X_fg - median(X_fg, 1)) ./ iqr_s;
    if spatial_weight > 0
        feat = [X_scaled / sqrt(B), spatial_weight * coords_norm];
    else
        feat = X_scaled / sqrt(B);
    end

    m = min(n_landmarks, n_fg);
    rng(0);
    centers = zeros(m, size(feat, 2));
    centers(1, :) = feat(1, :);
    min_d2 = sum((feat - centers(1, :)) .^ 2, 2);
    for k = 2:m
        cdf = cumsum(min_d2 / (sum(min_d2) + 1e-12));
        nxt = find(cdf >= rand(), 1, 'first');
        if isempty(nxt), nxt = k; end
        centers(k, :) = feat(nxt, :);
        min_d2 = min(min_d2, sum((feat - centers(k, :)) .^ 2, 2));
    end
    assign = ones(n_fg, 1);
    for it = 1:10
        d2 = sum(feat .^ 2, 2) + sum(centers .^ 2, 2)' - 2.0 * (feat * centers');
        [~, assign] = min(d2, [], 2);
        for k = 1:m
            mem = (assign == k);
            if any(mem), centers(k, :) = mean(feat(mem, :), 1); end
        end
    end
    X_clean = zeros(m, B); X_half1 = zeros(m, B); X_half2 = zeros(m, B); keep = false(m, 1);
    for k = 1:m
        idx_m = find(assign == k);
        if ~isempty(idx_m)
            keep(k) = true;
            X_clean(k, :) = mean(X_fg(idx_m, :), 1);
            if numel(idx_m) >= 2
                X_half1(k, :) = mean(X_fg(idx_m(1:2:end), :), 1);
                X_half2(k, :) = mean(X_fg(idx_m(2:2:end), :), 1);
            else
                X_half1(k, :) = X_clean(k, :); X_half2(k, :) = X_clean(k, :);
            end
        end
    end
    X_clean = X_clean(keep, :); X_half1 = X_half1(keep, :); X_half2 = X_half2(keep, :);
    land_labels = [];
end

function [cube_out, bad_bands] = inject_mixed_band_noise(cube_in, frac, seed)
    cube_out = cube_in;
    if frac <= 0, bad_bands = []; return; end
    [H, W, B] = size(cube_in);
    rng(seed);
    n_bad = max(1, round(frac * B));
    bad_bands = sort(randperm(B, n_bad));
    for i = 1:n_bad
        b = bad_bands(i);
        mode_id = mod(i - 1, 3);
        if mode_id == 0
            cube_out(:, :, b) = min(1.0, max(0.0, cube_out(:, :, b) + 0.25 * randn(H, W)));
        elseif mode_id == 1
            band_img = cube_out(:, :, b);
            mask_sp = rand(H, W) < 0.25; salt = rand(H, W) > 0.5;
            band_img(mask_sp & salt) = 1.0; band_img(mask_sp & ~salt) = 0.0;
            cube_out(:, :, b) = band_img;
        else
            band_img = cube_out(:, :, b);
            bad_cols = rand(1, W) < 0.20;
            band_img(:, bad_cols) = repmat(rand(1, nnz(bad_cols)), H, 1);
            cube_out(:, :, b) = band_img;
        end
    end
end
