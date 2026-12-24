%% DEMO_PPHBS End-to-end MATLAB demonstration of Persistence-Preserving HBS
%  Run from the 'Topology BS' directory:
%    >> demo_pphbs
%
%  Zero external MATLAB toolboxes required. Supports synthetic benchmark
%  (with non-linear spectral loop, redundant groups, and noisy bands) or
%  loading real HSI cubes (e.g., Indian Pines / Pavia University .mat).

clear; clc; close all;
rng(2026);

fprintf('=================================================================\n');
fprintf(' Persistence-Preserving Hyperspectral Band Selection (PP-HBS)\n');
fprintf('=================================================================\n\n');

%% 1. Load or generate spatial-spectral HSI cube (H x W x B)
use_synthetic = true;
if use_synthetic
    [cube, gt, meta] = generate_synthetic_hsi(48, 48, 60);
    fprintf('Generated synthetic HSI cube: %d x %d x %d (%d classes)\n', ...
        size(cube, 1), size(cube, 2), size(cube, 3), max(gt(:)));
    fprintf('  - Informative absorption/edge bands: [%s]\n', num2str(meta.signal_bands));
    fprintf('  - High-variance noisy bands:       [%s]\n\n', num2str(meta.noisy_bands));
else
    % Example for real HSI datasets:
    % S1 = load('Indian_pines_corrected.mat'); cube = double(S1.indian_pines_corrected);
    % S2 = load('Indian_pines_gt.mat');        gt   = double(S2.indian_pines_gt);
    % cube = (cube - min(cube(:))) / (max(cube(:)) - min(cube(:)) + 1e-12);
end

[H, W, B] = size(cube);
k = 8; % Target number of bands to select

%% 2. Summarize cube into spatial-spectral superpixel landmarks
n_landmarks = 30;
fprintf('Extracting %d spatial-spectral landmarks (means + split-half patches)...\n', n_landmarks);
[X_clean, ~, X_half1, X_half2] = extract_spatial_landmarks(cube, gt, n_landmarks, 0.25);
fprintf('Landmark matrix size: %d x %d\n\n', size(X_clean, 1), size(X_clean, 2));

%% 3. Run Band Selection Methods
% 3a. Proposed PP-HBS (H0 + H1 persistent homology + intra-patch H0 noise filter)
fprintf('--- Running PP-HBS (H0 + H1) ---\n');
opts = struct('lambda1', 1.2, 'lambda_intra', 3.0, 'lambda_sp', 0.25, 'max_iter', 45, ...
    'lr', 0.85, 'compute_h1', true, 'min_gap', 2, 'refine_swaps', 2, ...
    'X_half1', X_half1, 'X_half2', X_half2, 'verbose', true);
t0 = tic;
[S_pphbs, w_pphbs, hist] = pphbs_select(X_clean, k, opts);
t_pphbs = toc(t0);

% 3b. Ablation: PP-HBS (H0 MST persistence only)
fprintf('\n--- Running PP-HBS Ablation (H0 only) ---\n');
opts_h0 = opts;
opts_h0.compute_h1 = false;
opts_h0.lambda1 = 0.0;
opts_h0.verbose = false;
[S_h0only, ~, ~] = pphbs_select(X_clean, k, opts_h0);

% 3c. Baseline: MVPCA (variance-based ranking on pixel sample)
X_pix = reshape(double(cube), H * W, B);
X_pix = X_pix(gt(:) > 0, :);
S_mvpca = select_mvpca(X_pix, k);

% 3d. Baseline: Correlation-Graph Clustering (pairwise graph topology baseline)
S_graph = select_corr_graph(X_pix, k);

% 3e. Baseline: Uniform wavelength spacing
S_unif = round(linspace(1, B, k));

%% 4. Evaluate Topological Preservation & Downstream Classification
methods = {'Full Bands', 'PP-HBS (H0+H1)', 'PP-HBS (H0 only)', 'CorrGraph (1D)', 'MVPCA (Variance)', 'Uniform'};
subsets = {1:B, S_pphbs, S_h0only, S_graph, S_mvpca, S_unif};

fprintf('\n=================================================================================\n');
fprintf('%-18s | %8s | %8s | %8s | %8s | %7s | %7s | %6s\n', ...
    'Method', 'W2(H0)', 'W2(H1)', 'GH-Bound', 'B1-L2', 'OA(%)', 'AA(%)', 'Kappa');
fprintf('---------------------------------------------------------------------------------\n');

results = struct();
for m = 1:numel(methods)
    S_cur = subsets{m};
    topo_m = evaluate_band_subset_topology(X_clean, S_cur, hist.ref, Inf, true);
    [oa, aa, kappa] = eval_knn_hsi(cube, gt, S_cur, 0.10, 3, 7);

    results(m).name = methods{m};
    results(m).bands = S_cur;
    results(m).topo = topo_m;
    results(m).oa = oa;
    results(m).aa = aa;
    results(m).kappa = kappa;

    fprintf('%-18s | %8.4f | %8.4f | %8.4f | %8.4f | %7.2f | %7.2f | %6.4f\n', ...
        methods{m}, topo_m.w2_h0, topo_m.w2_h1, topo_m.gh_bound, topo_m.betti1_l2, ...
        oa * 100, aa * 100, kappa);
end
fprintf('=================================================================================\n');
fprintf('PP-HBS runtime: %.2f s\n', t_pphbs);
fprintf('Selected bands:\n');
for m = 2:numel(methods)
    fprintf('  %-18s: [%s]\n', methods{m}, num2str(subsets{m}));
end

%% 5. Save diagnostic figure
fig = figure('Visible', 'off', 'Position', [100, 100, 1150, 750]);

subplot(2, 2, 1);
bar(1:B, w_pphbs, 'FaceColor', [0.15, 0.45, 0.75], 'EdgeColor', 'none'); hold on;
plot(S_pphbs, w_pphbs(S_pphbs), 'ro', 'MarkerSize', 6, 'LineWidth', 1.5);
if use_synthetic
    xline(meta.noisy_bands, '--r', 'Alpha', 0.4);
end
xlabel('Spectral Band Index'); ylabel('Learned Simplex Weight w_b');
title('PP-HBS Learned Band Weights (Red Dashed = Noisy Bands)');
grid on;

subplot(2, 2, 2);
plot(hist.w2_h0, 'LineWidth', 1.8); hold on;
plot(hist.w2_h1, 'LineWidth', 1.8);
plot(hist.loss, '--k', 'LineWidth', 1.2);
xlabel('Iteration'); ylabel('Metric / Loss');
legend('W_2(H_0)', 'W_2(H_1)', 'Total Loss', 'Location', 'northeast');
title('Stage 1 Differentiable Persistence Convergence');
grid on;

subplot(2, 2, 3);
d1_ref = hist.ref.dgm1_ref;
d1_sub = results(2).topo.dgm1;
if ~isempty(d1_ref)
    scatter(d1_ref(:, 1), d1_ref(:, 2), 45, [0.2 0.2 0.2], 'o', 'filled'); hold on;
end
if ~isempty(d1_sub)
    scatter(d1_sub(:, 1), d1_sub(:, 2), 55, [0.85 0.2 0.2], '^', 'LineWidth', 1.3);
end
max_d = max([hist.ref.D_ref(:); 1e-3]);
plot([0, max_d], [0, max_d], '--k');
xlabel('Birth \epsilon'); ylabel('Death \epsilon');
legend('Full Bands H_1', 'PP-HBS H_1', 'Location', 'southeast');
title('H_1 Persistence Diagram Preservation');
grid on;

subplot(2, 2, 4);
oa_vals = arrayfun(@(r) r.oa * 100, results);
w2_vals = arrayfun(@(r) r.topo.w2_total, results);
yyaxis left; bar(oa_vals, 0.55); ylabel('Overall Accuracy (%)'); ylim([0 105]);
yyaxis right; plot(1:numel(results), w2_vals, '-o', 'LineWidth', 1.8, 'MarkerSize', 7);
ylabel('Total Topological Distortion W_2');
set(gca, 'XTick', 1:numel(results), 'XTickLabel', methods, 'XTickLabelRotation', 20);
title('Topological Preservation vs. Classification Accuracy');
grid on;

saveas(fig, fullfile(pwd, 'pphbs_results.png'));
fprintf('Saved diagnostic plot to pphbs_results.png\n');

%% ===================== Local Helper Functions ===========================

function [cube, gt, meta] = generate_synthetic_hsi(H, W, B)
% Generates a synthetic 4-class HSI cube with:
%   - A non-linear curved manifold / transition loop across classes,
%   - Narrow spectral signatures in distinct windows,
%   - Redundant correlated bands across adjacent channels,
%   - High-variance noisy bands (to test robustness vs MVPCA).
    lambda = linspace(400, 2400, B);
    cube = zeros(H, W, B);
    gt = zeros(H, W);

    % Spatial quadrant layout + circular central mixing core (non-linear H1 loop)
    [cc, rr] = meshgrid(1:W, 1:H);
    cy = (H + 1) / 2; cx = (W + 1) / 2;
    rad = sqrt((rr - cy).^2 + (cc - cx).^2);
    ang = atan2(rr - cy, cc - cx);

    % Assign 4 classes with a ring-like angular continuum around center
    gt(rad > 4 & ang >= -pi   & ang < -pi/2) = 1;
    gt(rad > 4 & ang >= -pi/2 & ang < 0)     = 2;
    gt(rad > 4 & ang >= 0     & ang < pi/2)  = 3;
    gt(rad > 4 & ang >= pi/2  & ang <= pi)   = 4;
    % Inner ring belongs to classes smoothly alternating
    gt(rad <= 4) = 0; % background

    % Key spectral peak centers
    centers = [650, 980, 1320, 1680, 2050];
    [~, signal_bands] = min(abs(lambda(:) - centers), [], 1);

    % Continuous spectral angle parameter theta creates genuine manifold loop
    theta = ang;
    for r = 1:H
        for c = 1:W
            if gt(r, c) == 0
                base = 0.25 * ones(1, B);
            else
                t = theta(r, c);
                % Smooth continuum + class-discriminative Gaussian features
                continuum = 0.35 + 0.12 * cos(t) * exp(-((lambda - 650)/120).^2) ...
                                 + 0.12 * sin(t) * exp(-((lambda - 980)/120).^2) ...
                                 + 0.10 * cos(2*t) * exp(-((lambda - 1320)/140).^2);
                cls = gt(r, c);
                peak_shift = 0.18 * exp(-((lambda - centers(min(cls + 1, 5)))/90).^2);
                % Subtle broadband shared slope (redundant across all bands)
                broadband = 0.08 * (lambda - 400) / 2000;
                base = continuum + peak_shift + broadband;
            end
            cube(r, c, :) = reshape(base, 1, 1, B) + 0.012 * randn(1, 1, B);
        end
    end

    % Inject 6 high-variance uninformative noise bands (atmospheric absorption windows)
    noisy_bands = [22, 23, 24, 43, 44, 45];
    for nb = noisy_bands
        cube(:, :, nb) = 0.5 + 0.35 * randn(H, W);
    end

    meta = struct('lambda', lambda, 'signal_bands', signal_bands, 'noisy_bands', noisy_bands);
end

function S = select_mvpca(X, k)
% Variance-based band ranking baseline (MVPCA-style diagonal variance).
    v = var(X, 0, 1);
    [~, order] = sort(v, 'descend');
    S = sort(order(1:k));
end

function S = select_corr_graph(X, k)
% Pairwise correlation graph clustering baseline: builds band similarity graph
% and picks medoid band from k spectral clusters.
    B = size(X, 2);
    C = abs(corrcoef(X));
    C(isnan(C)) = 0;
    dist_b = 1 - C;
    % Greedy k-medoids / farthest-first medoid initialization on band graph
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

function [oa, aa, kappa] = eval_knn_hsi(cube, gt, S, train_ratio, K_nn, seed)
% Pure base-MATLAB stratified k-NN evaluation (no Statistics Toolbox needed).
    [H, W, B] = size(cube);
    X_sub = reshape(double(cube(:, :, S)), H * W, numel(S));
    y = gt(:);
    classes = unique(y(y > 0));
    rng(seed);

    tr_idx = [];
    te_idx = [];
    for c_i = 1:numel(classes)
        c = classes(c_i);
        idx_c = find(y == c);
        perm = idx_c(randperm(numel(idx_c)));
        n_tr = max(2, round(train_ratio * numel(perm)));
        tr_idx = [tr_idx; perm(1:n_tr)]; %#ok<AGROW>
        te_idx = [te_idx; perm((n_tr + 1):end)]; %#ok<AGROW>
    end

    X_tr = X_sub(tr_idx, :);
    y_tr = y(tr_idx);
    X_te = X_sub(te_idx, :);
    y_te = y(te_idx);

    % Pairwise Euclidean distance between test and train pixels
    D2 = sum(X_te.^2, 2) + sum(X_tr.^2, 2)' - 2.0 * (X_te * X_tr');
    [~, nn_idx] = mink(D2, K_nn, 2);
    y_pred = mode(y_tr(nn_idx), 2);

    % Confusion matrix, OA, AA, Kappa
    nc = numel(classes);
    cm = zeros(nc, nc);
    for i = 1:numel(y_te)
        r = find(classes == y_te(i), 1);
        c = find(classes == y_pred(i), 1);
        cm(r, c) = cm(r, c) + 1;
    end
    total = sum(cm(:));
    oa = sum(diag(cm)) / total;
    row_sums = sum(cm, 2);
    col_sums = sum(cm, 1)';
    aa = mean(diag(cm) ./ max(row_sums, 1));
    pe = sum(row_sums .* col_sums) / (total ^ 2);
    kappa = (oa - pe) / max(1 - pe, 1e-12);
end
