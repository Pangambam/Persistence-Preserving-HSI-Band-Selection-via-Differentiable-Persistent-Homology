%% RUN_REAL_DATASETS_BENCHMARK
%  Benchmarks Persistence-Preserving Hyperspectral Band Selection (PP-HBS)
%  against classical and graph-based baselines across all 4 real HSI datasets
%  in datasets/:
%    1. Indian Pines   (145 x 145 x 200, 16 classes)
%    2. Salinas        (512 x 217 x 204, 16 classes)
%    3. Pavia Univ.    (610 x 340 x 103,  9 classes)
%    4. Pavia Centre   (1096 x 715 x 102, 9 classes)
%
%  Also runs a multi-k band-count sweep (k = 5, 10, 15, 20, 25) on Indian Pines
%  and Pavia University, and saves summary tables and diagnostic figures.

clear; clc; close all;
rng(2026);

datasets_cfg = {
    'Indian Pines',     fullfile('datasets', 'Indian Pines', 'Indian_pines.mat'),  'indian_pines_corrected', fullfile('datasets', 'Indian Pines', 'Indian_pines_gt.mat'),  'indian_pines_gt',  0.10, 38;
    'Salinas',          fullfile('datasets', 'Salinas', 'Salinas.mat'),            'salinas_corrected',      fullfile('datasets', 'Salinas', 'Salinas_gt.mat'),            'salinas_gt',       0.05, 38;
    'Pavia University', fullfile('datasets', 'Pavia', 'PaviaU.mat'),               'paviaU',                 fullfile('datasets', 'Pavia', 'PaviaU_gt.mat'),               'paviaU_gt',        0.05, 34;
    'Pavia Centre',     fullfile('datasets', 'Pavia Centre', 'Pavia.mat'),         'pavia',                  fullfile('datasets', 'Pavia Centre', 'Pavia_gt.mat'),         'pavia_gt',         0.02, 34;
};

k_main = 15;
methods = {'Full Bands', 'PP-HBS (H0+H1)', 'PP-HBS (H0 only)', 'E-FDPC', 'OPBS', 'CorrGraph (1D)', 'MVPCA', 'Uniform'};

all_summary = struct();

fprintf('==========================================================================================\n');
fprintf(' Real Hyperspectral Dataset Benchmark: PP-HBS vs. Existing Band Selection Methods (k=%d)\n', k_main);
fprintf('==========================================================================================\n\n');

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

    % Global min-max normalization to [0, 1] preserving relative band SNR
    cmin = min(cube(:));
    cmax = max(cube(:));
    cube = (cube - cmin) / max(cmax - cmin, 1e-12);

    [H, W, B] = size(cube);
    n_fg = nnz(gt > 0);
    n_cls = numel(unique(gt(gt > 0)));
    fprintf('>>> Dataset %d/%d: %s (%d x %d x %d, %d classes, %d labeled pixels, train=%.0f%%)\n', ...
        d_idx, size(datasets_cfg, 1), d_name, H, W, B, n_cls, n_fg, tr_ratio * 100);

    % Unsupervised spatial-spectral landmarks (uses cube only, gt=[] -> zero label leakage;
    % or pass foreground mask gt>0 when most of scene is empty background)
    % Here we pass gt > 0 ONLY as spatial ROI mask (never class IDs 1..C) so clusters cover labeled regions.
    t_lm = tic;
    [X_clean, ~, X_half1, X_half2] = extract_spatial_landmarks(cube, gt > 0, n_land, 0.25);
    fprintf('    Landmarks extracted: %d x %d in %.2f s\n', size(X_clean, 1), size(X_clean, 2), toc(t_lm));

    % Prepare a stratified subsample of foreground pixels (<= 5000) for unsupervised baselines
    fg_idx = find(gt(:) > 0);
    rng(100 + d_idx);
    if numel(fg_idx) > 5000
        sub_fg = fg_idx(randperm(numel(fg_idx), 5000));
    else
        sub_fg = fg_idx;
    end
    X_all_mat = reshape(cube, H * W, B);
    X_sample = X_all_mat(sub_fg, :);

    min_gap = max(2, floor(B / (3 * k_main)));

    % 1. PP-HBS (H0 + H1)
    opts = struct('lambda1', 1.0, 'lambda_intra', 2.0, 'lambda_sp', 0.20, 'max_iter', 35, ...
        'lr', 0.85, 'compute_h1', true, 'min_gap', min_gap, 'refine_swaps', 1, ...
        'X_half1', X_half1, 'X_half2', X_half2, 'verbose', false);
    t0 = tic;
    [S_pphbs, w_pphbs, hist_pphbs] = pphbs_select(X_clean, k_main, opts);
    t_pphbs = toc(t0);

    % 2. PP-HBS Ablation (H0 only)
    opts_h0 = opts;
    opts_h0.compute_h1 = false;
    opts_h0.lambda1 = 0.0;
    [S_h0only, ~, ~] = pphbs_select(X_clean, k_main, opts_h0);

    % 3. Baselines
    S_efdpc = select_efdpc(X_sample, k_main);
    S_opbs  = select_opbs(X_sample, k_main);
    S_graph = select_corr_graph(X_sample, k_main);
    S_mvpca = select_mvpca(X_sample, k_main);
    S_unif  = round(linspace(1, B, k_main));

    subsets = {1:B, S_pphbs, S_h0only, S_efdpc, S_opbs, S_graph, S_mvpca, S_unif};

    fprintf('    PP-HBS runtime: %.2f s | Selected: [%s]\n', t_pphbs, num2str(S_pphbs));
    fprintf('    --------------------------------------------------------------------------------------\n');
    fprintf('    %-18s | %8s | %8s | %8s | %8s | %7s | %7s | %6s\n', ...
        'Method', 'W2(H0)', 'W2(H1)', 'GH-Bound', 'B1-L2', 'OA(%)', 'AA(%)', 'Kappa');
    fprintf('    --------------------------------------------------------------------------------------\n');

    d_res = struct();
    for m = 1:numel(methods)
        S_cur = subsets{m};
        topo_m = evaluate_band_subset_topology(X_clean, S_cur, hist_pphbs.ref, Inf, true);
        [oa, aa, kappa] = eval_knn_batched(X_all_mat, gt(:), S_cur, tr_ratio, 3, 2026);

        d_res(m).method = methods{m};
        d_res(m).bands  = S_cur;
        d_res(m).w2_h0  = topo_m.w2_h0;
        d_res(m).w2_h1  = topo_m.w2_h1;
        d_res(m).gh     = topo_m.gh_bound;
        d_res(m).b1_l2  = topo_m.betti1_l2;
        d_res(m).oa     = oa * 100;
        d_res(m).aa     = aa * 100;
        d_res(m).kappa  = kappa;

        fprintf('    %-18s | %8.4f | %8.4f | %8.4f | %8.4f | %7.2f | %7.2f | %6.4f\n', ...
            methods{m}, topo_m.w2_h0, topo_m.w2_h1, topo_m.gh_bound, topo_m.betti1_l2, ...
            oa * 100, aa * 100, kappa);
    end
    fprintf('\n');

    all_summary(d_idx).name = d_name;
    all_summary(d_idx).results = d_res;
    all_summary(d_idx).w_pphbs = w_pphbs;
    all_summary(d_idx).hist = hist_pphbs;
    all_summary(d_idx).runtime = t_pphbs;

    clear cube X_all_mat S1 S2;
end

%% Multi-k Band-Count Sweep on Indian Pines and Pavia University
k_grid = [5, 10, 15, 20, 25];
sweep_datasets = [1, 3]; % Indian Pines & Pavia University
sweep_methods = {'PP-HBS (H0+H1)', 'E-FDPC', 'OPBS', 'CorrGraph (1D)', 'MVPCA', 'Uniform'};
sweep_oa = zeros(numel(sweep_datasets), numel(k_grid), numel(sweep_methods));
sweep_w2 = zeros(numel(sweep_datasets), numel(k_grid), numel(sweep_methods));

fprintf('==========================================================================================\n');
fprintf(' Multi-k Band-Count Sweep (k = [5, 10, 15, 20, 25]) on Indian Pines & Pavia University\n');
fprintf('==========================================================================================\n');

for s_i = 1:numel(sweep_datasets)
    d_idx = sweep_datasets(s_i);
    d_name   = datasets_cfg{d_idx, 1};
    S1 = load(datasets_cfg{d_idx, 2}, datasets_cfg{d_idx, 3});
    S2 = load(datasets_cfg{d_idx, 4}, datasets_cfg{d_idx, 5});
    cube = double(S1.(datasets_cfg{d_idx, 3}));
    gt   = double(S2.(datasets_cfg{d_idx, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio = datasets_cfg{d_idx, 6};
    n_land   = datasets_cfg{d_idx, 7};

    [X_clean, ~, X_half1, X_half2] = extract_spatial_landmarks(cube, gt > 0, n_land, 0.25);
    X_all_mat = reshape(cube, H * W, B);
    fg_idx = find(gt(:) > 0);
    rng(100 + d_idx);
    sub_fg = fg_idx(randperm(numel(fg_idx), min(5000, numel(fg_idx))));
    X_sample = X_all_mat(sub_fg, :);

    fprintf('\n>>> Sweep on %s:\n', d_name);
    for ki = 1:numel(k_grid)
        kk = k_grid(ki);
        mg = max(2, floor(B / (3 * kk)));
        opts_k = struct('lambda1', 1.0, 'lambda_intra', 2.0, 'lambda_sp', 0.20, 'max_iter', 35, ...
            'lr', 0.85, 'compute_h1', true, 'min_gap', mg, 'refine_swaps', 1, ...
            'X_half1', X_half1, 'X_half2', X_half2, 'verbose', false);
        [Sk_pphbs, ~, hist_k] = pphbs_select(X_clean, kk, opts_k);
        Sk_efdpc = select_efdpc(X_sample, kk);
        Sk_opbs  = select_opbs(X_sample, kk);
        Sk_graph = select_corr_graph(X_sample, kk);
        Sk_mvpca = select_mvpca(X_sample, kk);
        Sk_unif  = round(linspace(1, B, kk));
        Sk_list = {Sk_pphbs, Sk_efdpc, Sk_opbs, Sk_graph, Sk_mvpca, Sk_unif};

        line_str = sprintf('  k=%2d OA(%%): ', kk);
        for mi = 1:numel(sweep_methods)
            [oa, ~, ~] = eval_knn_batched(X_all_mat, gt(:), Sk_list{mi}, tr_ratio, 3, 2026);
            topo_k = evaluate_band_subset_topology(X_clean, Sk_list{mi}, hist_k.ref, Inf, true);
            sweep_oa(s_i, ki, mi) = oa * 100;
            sweep_w2(s_i, ki, mi) = topo_k.w2_total;
            line_str = [line_str, sprintf('%s=%.2f  ', sweep_methods{mi}, oa * 100)]; %#ok<AGROW>
        end
        fprintf('%s\n', line_str);
    end
    clear cube X_all_mat S1 S2;
end

%% Save Summary Results and Diagnostic Figure
save('real_benchmark_results.mat', 'all_summary', 'k_grid', 'sweep_methods', 'sweep_oa', 'sweep_w2');

fig = figure('Visible', 'off', 'Position', [80, 80, 1280, 820]);

% Top-left: OA comparison across all 4 datasets at k=15
subplot(2, 2, 1);
oa_mat = zeros(numel(all_summary), numel(methods));
for d_idx = 1:numel(all_summary)
    oa_mat(d_idx, :) = [all_summary(d_idx).results.oa];
end
bar(oa_mat);
set(gca, 'XTickLabel', {all_summary.name}, 'XTickLabelRotation', 15);
ylabel('Overall Accuracy (%)'); ylim([0 105]);
legend(methods, 'Location', 'southoutside', 'NumColumns', 4, 'FontSize', 7.5);
title(sprintf('Classification OA Across Real Datasets (k = %d)', k_main));
grid on;

% Top-right: Total Topological Distortion W2 across datasets at k=15 (excluding Full Bands=0)
subplot(2, 2, 2);
w2_mat = zeros(numel(all_summary), numel(methods) - 1);
for d_idx = 1:numel(all_summary)
    r = all_summary(d_idx).results;
    w2_mat(d_idx, :) = arrayfun(@(x) hypot(x.w2_h0, x.w2_h1), r(2:end));
end
bar(w2_mat);
set(gca, 'XTickLabel', {all_summary.name}, 'XTickLabelRotation', 15);
ylabel('Total Topological Distortion W_2');
legend(methods(2:end), 'Location', 'southoutside', 'NumColumns', 4, 'FontSize', 7.5);
title(sprintf('Topological Distortion W_2 Across Real Datasets (k = %d)', k_main));
grid on;

% Bottom-left: Multi-k OA Sweep on Indian Pines
subplot(2, 2, 3);
hold on;
markers = {'-o', '--s', '-.^', ':d', '-x', '--+'};
for mi = 1:numel(sweep_methods)
    lw = 1.3; if mi == 1, lw = 2.2; end
    plot(k_grid, squeeze(sweep_oa(1, :, mi)), markers{mi}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Selected Bands k'); ylabel('Overall Accuracy (%)');
title('Indian Pines: Multi-k Accuracy Curve');
legend(sweep_methods, 'Location', 'southeast', 'FontSize', 7.5);
grid on;

% Bottom-right: Multi-k OA Sweep on Pavia University
subplot(2, 2, 4);
hold on;
for mi = 1:numel(sweep_methods)
    lw = 1.3; if mi == 1, lw = 2.2; end
    plot(k_grid, squeeze(sweep_oa(2, :, mi)), markers{mi}, 'LineWidth', lw, 'MarkerSize', 6);
end
xlabel('Selected Bands k'); ylabel('Overall Accuracy (%)');
title('Pavia University: Multi-k Accuracy Curve');
legend(sweep_methods, 'Location', 'southeast', 'FontSize', 7.5);
grid on;

saveas(fig, fullfile(pwd, 'real_benchmark_results.png'));
fprintf('\nSaved real_benchmark_results.mat and real_benchmark_results.png\n');

%% ===================== Baseline & Batched Evaluation Helpers =============

function S = select_mvpca(X, k)
    v = var(X, 0, 1);
    [~, order] = sort(v, 'descend');
    S = sort(order(1:k));
end

function S = select_corr_graph(X, k)
    C = abs(corrcoef(X));
    C(isnan(C)) = 0;
    dist_b = 1 - C;
    deg = sum(C, 2);
    [~, first_b] = max(deg);
    S = zeros(1, k);
    S(1) = first_b;
    min_d = dist_b(:, first_b);
    for i = 2:k
        [~, nxt] = max(min_d);
        S(i) = nxt;
        min_d = min(min_d, dist_b(:, nxt));
    end
    S = sort(S);
end

function S = select_efdpc(X, k)
% Enhanced Fast Density-Peak Clustering (E-FDPC) band selection baseline.
% Uses band-to-band Euclidean distance across normalized band vectors.
    [n, B] = size(X);
    Xn = X - mean(X, 1);
    norms = sqrt(sum(Xn .^ 2, 1));
    norms(norms < 1e-12) = 1.0;
    Xn = Xn ./ norms;

    D_band = sqrt(max(2.0 - 2.0 * (Xn' * Xn), 0));
    D_band(1:(B+1):end) = 0;
    tri_vals = D_band(triu(true(B), 1));
    dc = prctile_fallback(tri_vals, 2);
    dc = max(dc, 1e-6);

    rho = sum(exp(-(D_band / dc) .^ 2), 2) - 1;
    [~, rho_order] = sort(rho, 'descend');
    delta = zeros(B, 1);
    max_d = max(D_band(:));
    delta(rho_order(1)) = max_d;
    for i = 2:B
        idx_i = rho_order(i);
        higher = rho_order(1:(i - 1));
        delta(idx_i) = min(D_band(idx_i, higher));
    end
    gamma = (rho / max(max(rho), 1e-12)) .* (delta / max(max(delta), 1e-12));
    [~, g_ord] = sort(gamma, 'descend');
    S = sort(g_ord(1:k))';
end

function q = prctile_fallback(v, p)
    vs = sort(v(:));
    idx = max(1, min(numel(vs), round((p / 100) * numel(vs))));
    q = vs(idx);
end

function S = select_opbs(X, k)
% Orthogonal-Projection-based Band Selection (OPBS) via greedy QR / Gram-Schmidt
% maximizing the residual volume spanned by the selected bands.
    [~, B] = size(X);
    R = X - mean(X, 1);
    S = zeros(1, k);
    used = false(1, B);
    for i = 1:k
        energies = sum(R .^ 2, 1);
        energies(used) = -1;
        [~, best_b] = max(energies);
        S(i) = best_b;
        used(best_b) = true;
        q = R(:, best_b);
        nq = norm(q);
        if nq > 1e-12
            q = q / nq;
            R = R - q * (q' * R);
        end
    end
    S = sort(S);
end

function [oa, aa, kappa] = eval_knn_batched(X_all, y, S, train_ratio, K_nn, seed)
% Memory-safe batched 3-NN classifier in pure base MATLAB (handles >140k pixels).
    X_sub = X_all(:, S);
    classes = unique(y(y > 0));
    rng(seed);

    tr_idx = [];
    te_idx = [];
    for c_i = 1:numel(classes)
        c = classes(c_i);
        idx_c = find(y == c);
        perm = idx_c(randperm(numel(idx_c)));
        n_tr = max(3, round(train_ratio * numel(perm)));
        tr_idx = [tr_idx; perm(1:n_tr)]; %#ok<AGROW>
        te_idx = [te_idx; perm((n_tr + 1):end)]; %#ok<AGROW>
    end

    X_tr = X_sub(tr_idx, :);
    y_tr = y(tr_idx);
    tr_norm2 = sum(X_tr .^ 2, 2)';

    n_te = numel(te_idx);
    y_te = y(te_idx);
    y_pred = zeros(n_te, 1);

    batch_size = 2000;
    for s_pos = 1:batch_size:n_te
        e_pos = min(n_te, s_pos + batch_size - 1);
        Xb = X_sub(te_idx(s_pos:e_pos), :);
        D2 = sum(Xb .^ 2, 2) + tr_norm2 - 2.0 * (Xb * X_tr');
        [~, nn_idx] = mink(D2, K_nn, 2);
        y_pred(s_pos:e_pos) = mode(y_tr(nn_idx), 2);
    end

    nc = numel(classes);
    cm = zeros(nc, nc);
    for c_r = 1:nc
        mask_r = (y_te == classes(c_r));
        for c_c = 1:nc
            cm(c_r, c_c) = sum(y_pred(mask_r) == classes(c_c));
        end
    end
    total = sum(cm(:));
    oa = sum(diag(cm)) / total;
    row_sums = sum(cm, 2);
    col_sums = sum(cm, 1)';
    aa = mean(diag(cm) ./ max(row_sums, 1));
    pe = sum(row_sums .* col_sums) / (total ^ 2);
    kappa = (oa - pe) / max(1 - pe, 1e-12);
end
