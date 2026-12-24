function S = sota_hbs_baselines(method_name, X_sample, k, cube)
% SOTA_HBS_BASELINES Unified implementations of classical & SOTA HBS baselines.
%
%   S = sota_hbs_baselines(method_name, X_sample, k, cube)
%
%   Supported methods:
%     'OCF'       - Optimal Clustering Framework (Wang et al., IEEE TGRS 2018, NC-OC-FDPC)
%     'WaLuMI'    - Ward's Linkage Using Mutual Information (Martinez-Uso et al., IEEE TGRS 2007)
%     'ASPS'      - Adaptive Subspace Partition Strategy (Wang et al., IEEE TGRS 2019)
%     'E-FDPC'    - Enhanced Fast Density-Peak Clustering (Jia et al., IEEE TGRS 2016)
%     'OPBS'      - Orthogonal-Projection-Based Band Selection (Zhang et al., IEEE GRSL 2018)
%     'IVFS'      - Inclusion Value Feature Selection (Li et al., AAAI 2020, IVFS-l_inf)
%     'CorrGraph' - Pairwise correlation graph diversity / complex-network baseline
%     'MVPCA'     - Maximum-Variance PCA ranking (Chang et al., 1999)
%     'Uniform'   - Equal wavelength spacing

    if nargin < 4
        cube = [];
    end
    B = size(X_sample, 2);

    switch upper(strrep(method_name, '-', ''))
        case 'OCF'
            S = select_ocf_nc_fdpc(X_sample, k);
        case 'WALUMI'
            S = select_walumi(X_sample, k);
        case 'ASPS'
            S = select_asps(X_sample, k, cube);
        case 'EFDPC'
            S = select_efdpc(X_sample, k);
        case 'OPBS'
            S = select_opbs(X_sample, k);
        case 'IVFS'
            S = select_ivfs_linf(X_sample, k);
        case 'CORRGRAPH'
            S = select_corr_graph(X_sample, k);
        case 'MVPCA'
            S = select_mvpca(X_sample, k);
        case 'UNIFORM'
            S = round(linspace(1, B, k));
        otherwise
            error('Unknown baseline method: %s', method_name);
    end
    S = sort(unique(S(:)))';
end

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

function [S, gamma] = select_efdpc(X, k)
    B = size(X, 2);
    Xn = X - mean(X, 1);
    norms = sqrt(sum(Xn .^ 2, 1));
    norms(norms < 1e-12) = 1.0;
    Xn = Xn ./ norms;

    D_band = sqrt(max(2.0 - 2.0 * (Xn' * Xn), 0));
    D_band(1:(B+1):end) = 0;
    tri_vals = D_band(triu(true(B), 1));
    dc = max(prctile_sorted(tri_vals, 2), 1e-6);

    rho = sum(exp(-(D_band / dc) .^ 2), 2) - 1;
    [~, rho_order] = sort(rho, 'descend');
    delta = zeros(B, 1);
    delta(rho_order(1)) = max(D_band(:));
    for i = 2:B
        idx_i = rho_order(i);
        delta(idx_i) = min(D_band(idx_i, rho_order(1:(i - 1))));
    end
    gamma = (rho / max(max(rho), 1e-12)) .* (delta / max(max(delta), 1e-12));
    [~, g_ord] = sort(gamma, 'descend');
    S = sort(g_ord(1:k))';
end

function S = select_opbs(X, k)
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

function S = select_ocf_nc_fdpc(X, k)
% OCF (Normalized-Cut Optimal Clustering Framework + FDPC band ranking).
    [~, B] = size(X);
    Xn = X - mean(X, 1);
    norms = sqrt(sum(Xn .^ 2, 1));
    norms(norms < 1e-12) = 1.0;
    Xn = Xn ./ norms;

    D2 = max(2.0 - 2.0 * (Xn' * Xn), 0);
    sigma2 = max(median(D2(triu(true(B), 1))), 1e-6);
    W = exp(-D2 / (2.0 * sigma2));
    W = 0.5 * (W + W');

    % Prefix sums for O(1) Normalized-Cut interval association queries
    P = zeros(B + 1, B + 1);
    P(2:(B + 1), 2:(B + 1)) = cumsum(cumsum(W, 1), 2);
    deg_pref = [0; cumsum(sum(W, 2))];

    % Precompute interval NC score matrix M(a, b) = assoc(a..b) / vol(a..b)
    M = -inf(B, B);
    for a = 1:B
        for b = a:B
            assoc = P(b + 1, b + 1) - P(a, b + 1) - P(b + 1, a) + P(a, a);
            vol = deg_pref(b + 1) - deg_pref(a);
            if vol > 1e-12
                M(a, b) = assoc / vol;
            end
        end
    end

    % Exact O(k * B^2) Dynamic Programming for optimal contiguous partition
    dp = -inf(k, B);
    prev_cut = zeros(k, B);
    dp(1, :) = M(1, :);
    for r = 2:k
        for j = r:B
            best_v = -inf;
            best_p = r - 1;
            for p = (r - 1):(j - 1)
                val = dp(r - 1, p) + M(p + 1, j);
                if val > best_v
                    best_v = val;
                    best_p = p;
                end
            end
            dp(r, j) = best_v;
            prev_cut(r, j) = best_p;
        end
    end

    % Backtrack contiguous band intervals
    bounds = zeros(k, 2);
    cur_end = B;
    for r = k:-1:2
        p = prev_cut(r, cur_end);
        bounds(r, :) = [p + 1, cur_end];
        cur_end = p;
    end
    bounds(1, :) = [1, cur_end];

    % Rank bands within each optimal cluster using FDPC importance score
    [~, gamma] = select_efdpc(X, k);
    S = zeros(1, k);
    for r = 1:k
        a = bounds(r, 1);
        b = bounds(r, 2);
        [~, loc_idx] = max(gamma(a:b));
        S(r) = a + loc_idx - 1;
    end
    S = sort(S);
end

function S = select_walumi(X, k)
% WaLuMI: Ward's Linkage agglomerative clustering using Normalized Mutual Information.
    [N, B] = size(X);
    Q = 16; % Histogram bins

    % Discretize each band into 1..Q bins
    rows_sp = repmat((1:N)', B, 1);
    cols_sp = zeros(N * B, 1);
    for b = 1:B
        xb = X(:, b);
        bmin = min(xb); bmax = max(xb);
        if bmax - bmin < 1e-12
            qb = ones(N, 1);
        else
            qb = min(Q, max(1, floor(((xb - bmin) / (bmax - bmin)) * Q) + 1));
        end
        cols_sp(((b - 1) * N + 1):(b * N)) = (b - 1) * Q + qb;
    end
    M_sp = sparse(rows_sp, cols_sp, 1.0, N, B * Q);
    Joint = full(M_sp' * M_sp) / N;

    % Compute marginal entropies H_b and pairwise MI matrix
    H = zeros(B, 1);
    for b = 1:B
        idx = ((b - 1) * Q + 1):(b * Q);
        pb = diag(Joint(idx, idx));
        pb = pb(pb > 0);
        H(b) = -sum(pb .* log2(pb));
    end

    D_mi = zeros(B, B);
    for a = 1:(B - 1)
        ia = ((a - 1) * Q + 1):(a * Q);
        pa = diag(Joint(ia, ia));
        for b = (a + 1):B
            ib = ((b - 1) * Q + 1):(b * Q);
            pab = Joint(ia, ib);
            pb = diag(Joint(ib, ib));
            outer_p = pa * pb';
            valid = (pab > 0) & (outer_p > 0);
            mi = sum(pab(valid) .* log2(pab(valid) ./ outer_p(valid)));
            nmi = mi / max(sqrt(H(a) * H(b)), 1e-12);
            d_ab = max(0.0, 1.0 - min(1.0, nmi));
            D_mi(a, b) = d_ab;
            D_mi(b, a) = d_ab;
        end
    end

    % Exact Ward agglomerative clustering on D_mi^2 via Lance-Williams updates
    clusters = num2cell(1:B);
    D2 = D_mi .^ 2;
    D2(1:(B + 1):end) = inf;
    sizes = ones(B, 1);

    while numel(clusters) > k
        [min_val, lin] = min(D2(:));
        if ~isfinite(min_val), break; end
        [i, j] = ind2sub(size(D2), lin);
        if i > j, tmp = i; i = j; j = tmp; end

        ni = sizes(i); nj = sizes(j);
        nij = ni + nj;
        nc = numel(clusters);

        % Lance-Williams Ward update for distances to merged cluster (i U j)
        new_d2 = zeros(nc, 1);
        for m = 1:nc
            if m == i || m == j, continue; end
            nm = sizes(m);
            denom = ni + nj + nm;
            new_d2(m) = ((ni + nm) * D2(i, m) + (nj + nm) * D2(j, m) - nm * D2(i, j)) / denom;
        end
        D2(i, :) = new_d2';
        D2(:, i) = new_d2;
        D2(i, i) = inf;

        clusters{i} = [clusters{i}, clusters{j}];
        sizes(i) = nij;
        clusters(j) = [];
        sizes(j) = [];
        D2(j, :) = [];
        D2(:, j) = [];
    end

    % Select medoid band inside each cluster minimizing intra-cluster MI distance
    S = zeros(1, numel(clusters));
    for c = 1:numel(clusters)
        mem = clusters{c};
        if numel(mem) == 1
            S(c) = mem(1);
        else
            sub_d = sum(D_mi(mem, mem), 2);
            [~, best_loc] = min(sub_d);
            S(c) = mem(best_loc);
        end
    end
    S = sort(S);
end

function S = select_asps(X, k, cube)
% ASPS: Adaptive Subspace Partition Strategy + spatial noise-aware band selection.
    [~, B] = size(X);
    Xn = X - mean(X, 1);
    norms = sqrt(sum(Xn .^ 2, 1));
    norms(norms < 1e-12) = 1.0;
    Xn = Xn ./ norms;

    % Band-to-band distance matrix (normalized spectra)
    D_band = sqrt(max(2.0 - 2.0 * (Xn' * Xn), 0));

    % Coarse equal partition boundaries: z(1)=1 < z(2) < ... < z(k+1)=B+1
    z = round(linspace(1, B + 1, k + 1));

    % Adaptive boundary refinement maximizing inter-subspace separation ratio
    for pass = 1:2
        for r = 2:k
            left_lim = z(r - 1) + 1;
            right_lim = z(r + 1) - 1;
            if left_lim >= right_lim, continue; end
            best_pos = z(r);
            best_score = -inf;
            for pos = left_lim:right_lim
                g1 = z(r - 1):(pos - 1);
                g2 = pos:(z(r + 1) - 1);
                inter_d = mean(mean(D_band(g1, g2)));
                intra1 = mean(mean(D_band(g1, g1)));
                intra2 = mean(mean(D_band(g2, g2)));
                score = inter_d / max(0.5 * (intra1 + intra2), 1e-6);
                if score > best_score
                    best_score = score;
                    best_pos = pos;
                end
            end
            z(r) = best_pos;
        end
    end

    % Estimate band SNR (spatial Laplacian residual noise if cube provided, else band var)
    if ~isempty(cube)
        [H, W, ~] = size(cube);
        % Subsample spatial patch if huge to keep fast
        r_step = max(1, floor(H / 200));
        c_step = max(1, floor(W / 200));
        sub_c = cube(1:r_step:H, 1:c_step:W, :);
        ker = [0 -1 0; -1 4 -1; 0 -1 0] / 4.0;
        noise_var = zeros(B, 1);
        for b = 1:B
            res = conv2(sub_c(:, :, b), ker, 'valid');
            noise_var(b) = var(res(:));
        end
        sig_var = var(X, 0, 1)';
        snr_score = sig_var ./ max(noise_var, 1e-12);
    else
        snr_score = var(X, 0, 1)';
    end

    S = zeros(1, k);
    for r = 1:k
        a = z(r);
        b = z(r + 1) - 1;
        [~, loc_idx] = max(snr_score(a:b));
        S(r) = a + loc_idx - 1;
    end
    S = sort(S);
end

function S = select_ivfs_linf(X, k)
% IVFS-l_inf (Li, Wu, & Li, AAAI 2020): Topology-preserving feature selection
% via random-subset Inclusion Value on max-normalized pairwise distances.
    rng(2026);
    [N, B] = size(X);
    mu = mean(X, 1);
    sd = std(X, 0, 1);
    sd(sd < 1e-12) = 1.0;
    Xn = (X - mu) ./ sd;

    nt = min(N, 100);
    dt = max(k, round(0.3 * B));
    K_rep = 1000;

    score_sum = zeros(B, 1);
    counts = zeros(B, 1);
    for it = 1:K_rep
        rs = randperm(N, nt);
        fs = randperm(B, dt);
        Xs = Xn(rs, :);

        Da = pdist2(Xs, Xs);
        Da = Da / max(max(Da(:)), 1e-12);
        Ds = pdist2(Xs(:, fs), Xs(:, fs));
        Ds = Ds / max(max(Ds(:)), 1e-12);

        sc = -max(abs(Da(:) - Ds(:)));
        score_sum(fs) = score_sum(fs) + sc;
        counts(fs) = counts(fs) + 1;
    end

    iv = score_sum ./ max(counts, 1);
    iv(counts == 0) = -Inf;
    [~, ord] = sort(iv, 'descend');
    S = sort(ord(1:k))';
end

function q = prctile_sorted(v, p)
    vs = sort(v(:));
    idx = max(1, min(numel(vs), round((p / 100) * numel(vs))));
    q = vs(idx);
end
