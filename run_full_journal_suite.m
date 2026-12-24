%% RUN_FULL_JOURNAL_SUITE
%  Complete journal-grade evaluation for Adaptive PP-HBS:
%    Part 1: Multi-seed RBF-SVM (fitcecoc, Standardize=true, BoxConstraint=50)
%            across 4 real datasets (Indian Pines, Salinas, PaviaU, Pavia Centre)
%            against SOTA baselines: OCF, WaLuMI, ASPS, E-FDPC, OPBS,
%            CorrGraph, MVPCA, Uniform, and Full Bands.
%    Part 2: Multi-k RBF-SVM sweep (k = [5, 10, 15, 20, 25]) on Indian Pines & PaviaU.
%    Part 3: 5-variant Component Ablation Study (Indian Pines & PaviaU).
%    Part 4: Stress & Robustness Tests:
%            (a) Mixed Gaussian + Impulse + Dead-Stripe band corruption (0%, 10%, 20%)
%            (b) Low-training-sample ratio stress test (2%, 5%, 10%, 15%)
%            (c) Landmark sensitivity test (n = 25, 35, 45)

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
box_c = 50;
k_main = 15;

methods_all = {'Full Bands', 'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};
sota_names  = {'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};

%% ========================================================================
%  PART 1: 4-Dataset Benchmark at k = 15 (5-Seed RBF-SVM + Topological Metrics)
%  ========================================================================
fprintf('====================================================================================================\n');
fprintf(' PART 1: 4-Dataset SOTA Benchmark (k = %d, 5-Seed RBF-SVM C=%d, Standardized Selected Bands)\n', k_main, box_c);
fprintf('====================================================================================================\n\n');

part1 = struct();
for d_idx = 1:size(datasets_cfg, 1)
    d_name   = datasets_cfg{d_idx, 1};
    cube_f   = datasets_cfg{d_idx, 2};
    cube_var = datasets_cfg{d_idx, 3};
    gt_f     = datasets_cfg{d_idx, 4};
    gt_var   = datasets_cfg{d_idx, 5};
    tr_ratio = datasets_cfg{d_idx, 6};
    n_land   = datasets_cfg{d_idx, 7};

    S1 = load(cube_f, cube_var);
    S2 = load(gt_f, gt_var);
    cube = double(S1.(cube_var));
    gt   = double(S2.(gt_var));
    clear S1 S2;
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);

    fprintf('>>> Dataset %d/4: %s (%d x %d x %d, train=%.0f%%, strictly blind gt=[])\n', d_idx, d_name, H, W, B, tr_ratio * 100);
    t_lm0 = tic;
    [X_clean, ~, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, [], n_land, 0.05, true);
    t_lm = toc(t_lm0);

    X_all_mat = reshape(cube, H * W, B);
    nz_idx = find(any(abs(cube) > 1e-12, 3));
    if isempty(nz_idx), nz_idx = (1:(H * W))'; end
    rng(100 + d_idx);
    sub_nz = nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx))));
    X_sample = X_all_mat(sub_nz, :);

    min_gap = max(2, floor(B / (3 * k_main)));
    opts = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
        'use_stage2', true, 'min_gap', min_gap, 'refine_swaps', 1, ...
        'X_half1', X_half1, 'X_half2', X_half2, 'u_noise', u_noise_2d, 'verbose', false);

    t0 = tic;
    [S_pphbs, w_pphbs, hist_pphbs] = pphbs_select(X_clean, k_main, opts);
    t_pphbs = toc(t0);

    subsets = cell(1, numel(methods_all));
    base_times = zeros(1, numel(methods_all));
    subsets{1} = 1:B;
    subsets{2} = S_pphbs;
    base_times(2) = t_lm + t_pphbs;
    for b_i = 1:numel(sota_names)
        tb = tic;
        subsets{2 + b_i} = sota_hbs_baselines(sota_names{b_i}, X_sample, k_main, cube);
        base_times(2 + b_i) = toc(tb);
    end

    fprintf('    PP-HBS runtime: %.2fs (lm=%.2fs, opt=%.2fs, lambda1_eff=%.3f) | Selected: [%s]\n', ...
        t_lm + t_pphbs, t_lm, t_pphbs, hist_pphbs.lambda1_eff, num2str(S_pphbs));
    fprintf('    --------------------------------------------------------------------------------------------------\n');
    fprintf('    %-12s | %7s | %7s | %7s | %-15s | %-15s | %-13s\n', ...
        'Method', 'W2(H0)', 'W2(H1)', 'GH-Bnd', 'SVM OA (%)', 'SVM AA (%)', 'SVM Kappa');
    fprintf('    --------------------------------------------------------------------------------------------------\n');

    d_res = struct();
    for m = 1:numel(methods_all)
        S_cur = subsets{m};
        topo_m = evaluate_band_subset_topology(X_clean, S_cur, hist_pphbs.ref, Inf, true);
        svm_s = eval_svm_hsi(X_all_mat, gt(:), S_cur, tr_ratio, seeds_5, box_c);

        d_res(m).method  = methods_all{m};
        d_res(m).bands   = S_cur;
        d_res(m).runtime = base_times(m);
        d_res(m).w2_h0   = topo_m.w2_h0;
        d_res(m).w2_h1   = topo_m.w2_h1;
        d_res(m).gh      = topo_m.gh_bound;
        d_res(m).svm     = svm_s;

        fprintf('    %-12s | %7.4f | %7.4f | %7.4f | %6.2f +- %4.2f | %6.2f +- %4.2f | %.4f+-%.4f\n', ...
            methods_all{m}, topo_m.w2_h0, topo_m.w2_h1, topo_m.gh_bound, ...
            svm_s.oa_mean, svm_s.oa_std, svm_s.aa_mean, svm_s.aa_std, ...
            svm_s.kappa_mean, svm_s.kappa_std);
    end
    fprintf('\n');

    part1(d_idx).name = d_name;
    part1(d_idx).results = d_res;
    part1(d_idx).w_pphbs = w_pphbs;
    part1(d_idx).runtime = t_lm + t_pphbs;
    part1(d_idx).t_lm = t_lm;
    part1(d_idx).t_opt = t_pphbs;

    clear cube X_all_mat;
end
save('journal_suite_checkpoint.mat', 'part1');

%% ========================================================================
%  PART 2: Multi-k RBF-SVM Sweep (k = [5, 10, 15, 20, 25])
%  ========================================================================
k_grid = [5, 10, 15, 20, 25];
sweep_datasets = [1, 3]; % Indian Pines & Pavia University
sweep_methods = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};
sweep_oa_mean = zeros(numel(sweep_datasets), numel(k_grid), numel(sweep_methods));
sweep_oa_std  = zeros(numel(sweep_datasets), numel(k_grid), numel(sweep_methods));

fprintf('====================================================================================================\n');
fprintf(' PART 2: Multi-k RBF-SVM Sweep (k = [5, 10, 15, 20, 25], 3-Seed Mean OA %%, Blind gt=[])\n');
fprintf('====================================================================================================\n');

for s_i = 1:numel(sweep_datasets)
    d_idx = sweep_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    gt   = double(S2.(datasets_cfg{d_idx, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio = datasets_cfg{d_idx, 6};
    n_land   = datasets_cfg{d_idx, 7};

    [X_clean, ~, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, [], n_land, 0.05, true);
    X_all_mat = reshape(cube, H * W, B);
    nz_idx = find(any(abs(cube) > 1e-12, 3));
    if isempty(nz_idx), nz_idx = (1:(H * W))'; end
    rng(100 + d_idx);
    sub_nz = nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx))));
    X_sample = X_all_mat(sub_nz, :);

    fprintf('\n>>> Multi-k Sweep on %s:\n', d_name);
    for ki = 1:numel(k_grid)
        kk = k_grid(ki);
        mg = max(2, floor(B / (3 * kk)));
        opts_k = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
            'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
            'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
            'X_half1', X_half1, 'X_half2', X_half2, 'u_noise', u_noise_2d, 'verbose', false);
        [Sk_pphbs, ~, ~] = pphbs_select(X_clean, kk, opts_k);

        Sk_list = cell(1, numel(sweep_methods));
        Sk_list{1} = Sk_pphbs;
        for b_i = 1:numel(sota_names)
            Sk_list{1 + b_i} = sota_hbs_baselines(sota_names{b_i}, X_sample, kk, cube);
        end

        line_str = sprintf('  k=%2d: ', kk);
        for mi = 1:numel(sweep_methods)
            svm_k = eval_svm_hsi(X_all_mat, gt(:), Sk_list{mi}, tr_ratio, seeds_3, box_c);
            sweep_oa_mean(s_i, ki, mi) = svm_k.oa_mean;
            sweep_oa_std(s_i, ki, mi)  = svm_k.oa_std;
            line_str = [line_str, sprintf('%s=%.2f  ', sweep_methods{mi}, svm_k.oa_mean)]; %#ok<AGROW>
        end
        fprintf('%s\n', line_str);
    end
    clear cube X_all_mat S1 S2;
end
save('journal_suite_checkpoint.mat', 'part1', 'k_grid', 'sweep_methods', 'sweep_oa_mean', 'sweep_oa_std');

%% ========================================================================
%  PART 3: 5-Variant Component Ablation Study (Indian Pines & PaviaU, k=15)
%  ========================================================================
ablation_names = {'1. H0-Raw', '2. +ScaleNorm', '3. +IntraH0', '4. +AdaptiveH1', '5. +Stage2Swap (Full)'};
ablation_res = struct();

fprintf('\n====================================================================================================\n');
fprintf(' PART 3: Component Ablation Study (k = %d, 5-Seed RBF-SVM)\n', k_main);
fprintf('====================================================================================================\n');

for s_i = 1:numel(sweep_datasets)
    d_idx = sweep_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    gt   = double(S2.(datasets_cfg{d_idx, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio = datasets_cfg{d_idx, 6};
    n_land   = datasets_cfg{d_idx, 7};

    [X_clean, ~, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, [], n_land, 0.05, true);
    X_all_mat = reshape(cube, H * W, B);
    mg = max(2, floor(B / (3 * k_main)));

    base_o = struct('lambda1', 1.0, 'lambda_intra', 0.0, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', false, 'adaptive_h1', false, 'scale_normalize', false, ...
        'use_stage2', false, 'min_gap', mg, 'refine_swaps', 1, ...
        'X_half1', X_half1, 'X_half2', X_half2, 'u_noise', u_noise_2d, 'verbose', false);

    cfg_list = cell(1, 5);
    cfg_list{1} = base_o;                                                           % H0-Raw
    cfg_list{2} = setfield(base_o, 'scale_normalize', true);                        % +ScaleNorm
    cfg_list{3} = setfield(cfg_list{2}, 'lambda_intra', 0.08);                      % +IntraH0
    cfg_list{4} = setfield(setfield(cfg_list{3}, 'compute_h1', true), 'adaptive_h1', true); % +AdaptiveH1
    cfg_list{5} = setfield(cfg_list{4}, 'use_stage2', true);                        % +Stage2Swap

    % Evaluate topological distortion against Full PP-HBS clean SNR-weighted reference
    [~, ~, hist_ref_clean] = pphbs_select(X_clean, k_main, setfield(cfg_list{5}, 'max_iter', 1));

    fprintf('\n>>> Ablation on %s:\n', d_name);
    fprintf('    %-24s | %7s | %7s | %-15s | %-15s\n', 'Variant', 'W2(H0)', 'W2(H1)', 'SVM OA (%)', 'SVM AA (%)');
    fprintf('    -------------------------------------------------------------------------------\n');
    for v_i = 1:5
        [S_v, ~, ~] = pphbs_select(X_clean, k_main, cfg_list{v_i});
        topo_v = evaluate_band_subset_topology(X_clean, S_v, hist_ref_clean.ref, Inf, true);
        svm_v  = eval_svm_hsi(X_all_mat, gt(:), S_v, tr_ratio, seeds_5, box_c);

        ablation_res(s_i, v_i).dataset = d_name;
        ablation_res(s_i, v_i).variant = ablation_names{v_i};
        ablation_res(s_i, v_i).w2_h0   = topo_v.w2_h0;
        ablation_res(s_i, v_i).w2_h1   = topo_v.w2_h1;
        ablation_res(s_i, v_i).svm     = svm_v;

        fprintf('    %-24s | %7.4f | %7.4f | %6.2f +- %4.2f | %6.2f +- %4.2f\n', ...
            ablation_names{v_i}, topo_v.w2_h0, topo_v.w2_h1, ...
            svm_v.oa_mean, svm_v.oa_std, svm_v.aa_mean, svm_v.aa_std);
    end
    clear cube X_all_mat S1 S2;
end
save('journal_suite_checkpoint.mat', 'part1', 'k_grid', 'sweep_methods', 'sweep_oa_mean', 'sweep_oa_std', 'ablation_res');

%% ========================================================================
%  PART 4: Stress & Robustness Tests
%  ========================================================================
fprintf('\n====================================================================================================\n');
fprintf(' PART 4A: Noisy-Band Stress Test (Mixed Gaussian + Impulse + Stripe Corruption, 3-Seed RBF-SVM)\n');
fprintf('====================================================================================================\n');

corrupt_fracs = [0.00, 0.10, 0.20];
stress_methods = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA'};
stress_oa = zeros(numel(sweep_datasets), numel(corrupt_fracs), numel(stress_methods));
stress_clean_pct = zeros(numel(sweep_datasets), numel(corrupt_fracs), numel(stress_methods));

for s_i = 1:numel(sweep_datasets)
    d_idx = sweep_datasets(s_i);
    d_name = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube_orig = double(S1.(datasets_cfg{d_idx, 3}));
    gt        = double(S2.(datasets_cfg{d_idx, 5}));
    cube_orig = (cube_orig - min(cube_orig(:))) / max(max(cube_orig(:)) - min(cube_orig(:)), 1e-12);
    [H, W, B] = size(cube_orig);
    tr_ratio = datasets_cfg{d_idx, 6};
    n_land   = datasets_cfg{d_idx, 7};
    mg = max(2, floor(B / (3 * k_main)));

    fprintf('\n>>> Band Corruption Stress Test on %s:\n', d_name);
    for f_i = 1:numel(corrupt_fracs)
        frac = corrupt_fracs(f_i);
        [cube_c, bad_bands] = inject_mixed_band_noise(cube_orig, frac, 99 + 10 * s_i + f_i);
        [X_clean_c, ~, X_h1_c, X_h2_c, un_c] = extract_spatial_landmarks(cube_c, [], n_land, 0.05, true);

        X_all_c = reshape(cube_c, H * W, B);
        nz_idx = find(any(abs(cube_c) > 1e-12, 3));
        if isempty(nz_idx), nz_idx = (1:(H * W))'; end
        rng(300 + d_idx);
        sub_nz = nz_idx(randperm(numel(nz_idx), min(5000, numel(nz_idx))));
        X_samp_c = X_all_c(sub_nz, :);

        opts_c = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
            'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
            'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
            'X_half1', X_h1_c, 'X_half2', X_h2_c, 'u_noise', un_c, 'verbose', false);
        [S_c_pphbs, ~, ~] = pphbs_select(X_clean_c, k_main, opts_c);

        fprintf('  Corruption %.0f%% (%d bad bands):\n', frac * 100, numel(bad_bands));
        for mi = 1:numel(stress_methods)
            if mi == 1
                S_cur = S_c_pphbs;
            else
                S_cur = sota_hbs_baselines(stress_methods{mi}, X_samp_c, k_main, cube_c);
            end
            n_bad_picked = sum(ismember(S_cur, bad_bands));
            clean_pct = 100.0 * (1.0 - n_bad_picked / numel(S_cur));
            svm_c = eval_svm_hsi(X_all_c, gt(:), S_cur, tr_ratio, seeds_3, box_c);

            stress_oa(s_i, f_i, mi) = svm_c.oa_mean;
            stress_clean_pct(s_i, f_i, mi) = clean_pct;
            fprintf('    %-10s | Clean Bands: %5.1f%% (%2d/%2d) | SVM OA: %6.2f +- %4.2f%%\n', ...
                stress_methods{mi}, clean_pct, k_main - n_bad_picked, k_main, svm_c.oa_mean, svm_c.oa_std);
        end
    end
    clear cube_orig cube_c X_all_c S1 S2;
end

%% PART 4B & 4C: Low-Training-Sample Ratio & Landmark Count Sensitivity (Indian Pines)
fprintf('\n====================================================================================================\n');
fprintf(' PART 4B & 4C: Low-Sample Ratio & Landmark Count Robustness on Indian Pines (k = %d, RBF-SVM)\n', k_main);
fprintf('====================================================================================================\n');

S1 = load(datasets_cfg{1, 2}, datasets_cfg{1, 3});
S2 = load(datasets_cfg{1, 4}, datasets_cfg{1, 5});
cube_ip = double(S1.(datasets_cfg{1, 3}));
gt_ip   = double(S2.(datasets_cfg{1, 5}));
cube_ip = (cube_ip - min(cube_ip(:))) / max(max(cube_ip(:)) - min(cube_ip(:)), 1e-12);
[H_ip, W_ip, B_ip] = size(cube_ip);
X_all_ip = reshape(cube_ip, H_ip * W_ip, B_ip);

% Reuse k=15 selected bands from Part 1 for low-sample ratio test
train_ratios_grid = [0.02, 0.05, 0.10, 0.15];
low_sample_methods = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS'};
low_sample_oa = zeros(numel(train_ratios_grid), numel(low_sample_methods));
ip_res = part1(1).results;
idx_map = zeros(1, numel(low_sample_methods));
for li = 1:numel(low_sample_methods)
    idx_map(li) = find(strcmp({ip_res.method}, low_sample_methods{li}), 1);
end

fprintf('\n>>> Low-Training-Sample Ratio Stress Test (Indian Pines, 3-Seed RBF-SVM):\n');
for ri = 1:numel(train_ratios_grid)
    tr = train_ratios_grid(ri);
    line_str = sprintf('  train=%2.0f%%: ', tr * 100);
    for li = 1:numel(low_sample_methods)
        S_cur = ip_res(idx_map(li)).bands;
        svm_r = eval_svm_hsi(X_all_ip, gt_ip(:), S_cur, tr, seeds_3, box_c);
        low_sample_oa(ri, li) = svm_r.oa_mean;
        line_str = [line_str, sprintf('%s=%.2f  ', low_sample_methods{li}, svm_r.oa_mean)]; %#ok<AGROW>
    end
    fprintf('%s\n', line_str);
end

% Landmark sensitivity test (n = 25, 34, 45)
n_land_grid = [25, 34, 45];
land_sens = struct();
fprintf('\n>>> Landmark Count Sensitivity Test (Indian Pines, k = %d, 5-Seed RBF-SVM, Blind gt=[]):\n', k_main);
for ni = 1:numel(n_land_grid)
    nl = n_land_grid(ni);
    t_lmn = tic;
    [Xc_n, ~, Xh1_n, Xh2_n, un_n] = extract_spatial_landmarks(cube_ip, [], nl, 0.05, true);
    dt_lm = toc(t_lmn);
    opts_n = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
        'use_stage2', true, 'min_gap', max(2, floor(B_ip / (3 * k_main))), 'refine_swaps', 1, ...
        'X_half1', Xh1_n, 'X_half2', Xh2_n, 'u_noise', un_n, 'verbose', false);
    t0 = tic;
    [S_n, ~, hist_n] = pphbs_select(Xc_n, k_main, opts_n);
    dt_n = dt_lm + toc(t0);
    svm_n = eval_svm_hsi(X_all_ip, gt_ip(:), S_n, 0.10, seeds_5, box_c);

    land_sens(ni).n_landmarks = nl;
    land_sens(ni).runtime = dt_n;
    land_sens(ni).w2_h0 = hist_n.final_metrics.w2_h0;
    land_sens(ni).w2_h1 = hist_n.final_metrics.w2_h1;
    land_sens(ni).svm = svm_n;
    fprintf('  n=%2d | Time: %5.2fs | W2(H0)=%.4f | W2(H1)=%.4f | SVM OA: %.2f +- %.2f%%\n', ...
        nl, dt_n, hist_n.final_metrics.w2_h0, hist_n.final_metrics.w2_h1, ...
        svm_n.oa_mean, svm_n.oa_std);
end

save('journal_suite_results.mat', 'part1', 'k_grid', 'sweep_methods', 'sweep_oa_mean', ...
    'sweep_oa_std', 'ablation_res', 'corrupt_fracs', 'stress_methods', 'stress_oa', ...
    'stress_clean_pct', 'train_ratios_grid', 'low_sample_methods', 'low_sample_oa', 'land_sens');

%% ========================================================================
%  Generate Publication Figures
%  ========================================================================
% Figure 1: 4-Dataset Bar Chart + Multi-k Sweeps (RBF-SVM)
fig1 = figure('Visible', 'off', 'Position', [60, 60, 1360, 840]);
subplot(2, 2, [1, 2]);
oa_bar = zeros(numel(part1), numel(methods_all));
for d_i = 1:numel(part1)
    for m_i = 1:numel(methods_all)
        oa_bar(d_i, m_i) = part1(d_i).results(m_i).svm.oa_mean;
    end
end
bar(oa_bar);
set(gca, 'XTickLabel', {part1.name});
ylabel('5-Seed RBF-SVM OA (%)'); ylim([40 102]);
legend(methods_all, 'Location', 'southoutside', 'NumColumns', 5, 'FontSize', 8);
title(sprintf('RBF-SVM Classification Overall Accuracy Across 4 Real Datasets (k = %d)', k_main));
grid on;

subplot(2, 2, 3); hold on;
styles = {'-o', ':d', '--s', '-.^', ':v', '-p', '--*', '-.x', ':+', '--h'};
for mi = 1:numel(sweep_methods)
    lw = 1.3; if mi == 1, lw = 2.4; end
    plot(k_grid, squeeze(sweep_oa_mean(1, :, mi)), styles{mi}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Selected Bands k'); ylabel('3-Seed RBF-SVM OA (%)');
title('Indian Pines: Multi-k RBF-SVM Accuracy');
legend(sweep_methods, 'Location', 'southeast', 'FontSize', 7.5);
grid on;

subplot(2, 2, 4); hold on;
for mi = 1:numel(sweep_methods)
    lw = 1.3; if mi == 1, lw = 2.4; end
    plot(k_grid, squeeze(sweep_oa_mean(2, :, mi)), styles{mi}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Selected Bands k'); ylabel('3-Seed RBF-SVM OA (%)');
title('Pavia University: Multi-k RBF-SVM Accuracy');
legend(sweep_methods, 'Location', 'southeast', 'FontSize', 7.5);
grid on;
saveas(fig1, fullfile(pwd, 'fig1_sota_and_sweep.png'));

% Figure 2: Ablation + Noise Corruption Stress Test + Low-Sample Robustness
fig2 = figure('Visible', 'off', 'Position', [80, 80, 1360, 840]);

subplot(2, 2, 1);
ab_oa = zeros(5, 2);
for v_i = 1:5
    ab_oa(v_i, 1) = ablation_res(1, v_i).svm.oa_mean;
    ab_oa(v_i, 2) = ablation_res(2, v_i).svm.oa_mean;
end
bar(ab_oa);
set(gca, 'XTickLabel', ablation_names, 'XTickLabelRotation', 15);
ylabel('5-Seed RBF-SVM OA (%)'); ylim([60 100]);
legend({'Indian Pines', 'Pavia University'}, 'Location', 'southeast');
title('Component Ablation Study (k = 15)');
grid on;

subplot(2, 2, 2); hold on;
for mi = 1:numel(stress_methods)
    lw = 1.3; if mi == 1, lw = 2.4; end
    plot(corrupt_fracs * 100, squeeze(stress_oa(1, :, mi)), styles{mi}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Corrupted Bands (%)'); ylabel('3-Seed RBF-SVM OA (%)');
title('Indian Pines: Noise-Band Stress Test (Gaussian + Impulse + Stripe)');
legend(stress_methods, 'Location', 'southwest', 'FontSize', 7.5);
grid on;

subplot(2, 2, 3);
bar(corrupt_fracs * 100, squeeze(stress_clean_pct(1, :, :)));
xlabel('Corrupted Bands (%)'); ylabel('Clean Bands Retained (%)'); ylim([0 105]);
legend(stress_methods, 'Location', 'southwest', 'NumColumns', 2, 'FontSize', 7.5);
title('Indian Pines: Unsupervised Noise-Band Rejection Rate');
grid on;

subplot(2, 2, 4); hold on;
for li = 1:numel(low_sample_methods)
    lw = 1.3; if li == 1, lw = 2.4; end
    plot(train_ratios_grid * 100, low_sample_oa(:, li), styles{li}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Training Sample Ratio (%)'); ylabel('3-Seed RBF-SVM OA (%)');
title('Indian Pines: Low-Training-Sample Robustness (k = 15)');
legend(low_sample_methods, 'Location', 'southeast', 'FontSize', 7.5);
grid on;

saveas(fig2, fullfile(pwd, 'fig2_ablation_and_robustness.png'));
fprintf('\nSaved journal_suite_results.mat, fig1_sota_and_sweep.png, fig2_ablation_and_robustness.png\n');

%% ===================== Helper: Mixed Realistic Band Corruption ==========
function [cube_out, bad_bands] = inject_mixed_band_noise(cube_in, frac, seed)
    cube_out = cube_in;
    if frac <= 0
        bad_bands = [];
        return;
    end
    [H, W, B] = size(cube_in);
    rng(seed);
    n_bad = max(1, round(frac * B));
    bad_bands = sort(randperm(B, n_bad));
    for i = 1:n_bad
        b = bad_bands(i);
        mode_id = mod(i - 1, 3);
        if mode_id == 0
            % High-variance Gaussian atmospheric noise
            cube_out(:, :, b) = min(1.0, max(0.0, cube_out(:, :, b) + 0.25 * randn(H, W)));
        elseif mode_id == 1
            % Salt-and-pepper impulse corruption (25% pixels)
            band_img = cube_out(:, :, b);
            mask_sp = rand(H, W) < 0.25;
            salt = rand(H, W) > 0.5;
            band_img(mask_sp & salt) = 1.0;
            band_img(mask_sp & ~salt) = 0.0;
            cube_out(:, :, b) = band_img;
        else
            % Dead/corrupted vertical detector stripes (20% columns)
            band_img = cube_out(:, :, b);
            bad_cols = rand(1, W) < 0.20;
            band_img(:, bad_cols) = repmat(rand(1, nnz(bad_cols)), H, 1);
            cube_out(:, :, b) = band_img;
        end
    end
end
