function [dgm0, dgm1, info] = compute_vr_persistence_z2(X, w, max_radius, compute_h1, scale_normalize)
% COMPUTE_VR_PERSISTENCE_Z2 Exact Vietoris-Rips Z2 persistent homology (H0, H1).
%
%   [dgm0, dgm1, info] = compute_vr_persistence_z2(X, w, max_radius, compute_h1, scale_normalize)
%
%   Inputs:
%     X               - n x B matrix of superpixel / landmark spectral vectors.
%     w               - B x 1 nonnegative band weight vector.
%     max_radius      - Upper distance cutoff for 2-skeleton (default: Inf).
%     compute_h1      - Logical flag to compute H1 via Z2 boundary reduction (default: true).
%     scale_normalize - Normalize pairwise distances by RMS pairwise distance so
%                       diagrams are invariant to subset size k vs B (default: true).
%
%   Outputs:
%     dgm0 - (n-1) x 2 array of finite H0 [birth, death] pairs.
%     dgm1 - m1 x 2 array of finite H1 [birth, death] pairs.
%     info - Struct containing determining edge pairs for subgradient flow:
%            .D, .scale, .h0_death_edges, .h1_birth_edges, .h1_death_edges

    if nargin < 3 || isempty(max_radius)
        max_radius = Inf;
    end
    if nargin < 4 || isempty(compute_h1)
        compute_h1 = true;
    end
    if nargin < 5 || isempty(scale_normalize)
        scale_normalize = true;
    end

    [n, ~] = size(X);
    w = w(:);

    % Weighted pairwise squared distances over active bands
    D2 = zeros(n, n);
    active = find(w > 1e-14);
    for idx = 1:numel(active)
        b = active(idx);
        xb = X(:, b);
        D2 = D2 + w(b) * ((xb - xb') .^ 2);
    end
    D = sqrt(max(D2, 0));

    % Enumerate undirected edges (u < v)
    [U, V] = find(triu(true(n), 1));
    edge_idx_lin = sub2ind([n, n], U, V);
    W_all = D(edge_idx_lin);

    if scale_normalize
        rms_scale = sqrt(max(mean(W_all .^ 2), 1e-14));
        D = D / rms_scale;
        W_all = W_all / rms_scale;
    else
        rms_scale = 1.0;
    end

    % Sort all edges by (weight, u, v) for exact Kruskal MST (H0)
    [~, order_all] = sortrows([W_all, U, V]);
    U_s = U(order_all);
    V_s = V(order_all);
    W_s = W_all(order_all);

    % Union-Find for exact H0 persistence
    parent = 1:n;
    rk = zeros(1, n);
    dgm0 = zeros(n - 1, 2);
    h0_death_edges = zeros(n - 1, 2);
    cnt0 = 0;

    for e = 1:numel(W_s)
        u = U_s(e);
        v = V_s(e);
        ru = u; while parent(ru) ~= ru, ru = parent(ru); end
        rv = v; while parent(rv) ~= rv, rv = parent(rv); end
        if ru ~= rv
            cnt0 = cnt0 + 1;
            dgm0(cnt0, :) = [0.0, W_s(e)];
            h0_death_edges(cnt0, :) = [u, v];
            if rk(ru) < rk(rv)
                parent(ru) = rv;
            elseif rk(ru) > rk(rv)
                parent(rv) = ru;
            else
                parent(rv) = ru;
                rk(ru) = rk(ru) + 1;
            end
            if cnt0 == n - 1
                break;
            end
        end
    end
    dgm0 = dgm0(1:cnt0, :);
    h0_death_edges = h0_death_edges(1:cnt0, :);

    dgm1 = zeros(0, 2);
    h1_birth_edges = zeros(0, 2);
    h1_death_edges = zeros(0, 2);

    if compute_h1 && n >= 3
        if isfinite(max_radius)
            keep = W_s <= max_radius;
        else
            keep = true(numel(W_s), 1);
        end
        U_f = U_s(keep);
        V_f = V_s(keep);
        W_f = W_s(keep);
        E = numel(W_f);

        % Cycle rank dim(ker d1) = E - number of MST edges in filtered graph
        % Exact early-exit threshold when all H1 cycles are killed
        mst_in_filt = sum(dgm0(:, 2) <= max_radius);
        max_possible_pivots = E - mst_in_filt;

        edge_id_mat = zeros(n, n);
        lin_f = sub2ind([n, n], U_f, V_f);
        edge_id_mat(lin_f) = 1:E;

        % Fast vectorized triangle enumeration from filtered edge list
        if ~isfinite(max_radius)
            [tU, tV, tZ] = find_all_triples(n);
            e_uv = edge_id_mat(sub2ind([n, n], tU, tV));
            e_uz = edge_id_mat(sub2ind([n, n], tU, tZ));
            e_vz = edge_id_mat(sub2ind([n, n], tV, tZ));
        else
            adj = (edge_id_mat > 0);
            adj = adj | adj';
            tU = []; tV = []; tZ = [];
            for u = 1:(n - 2)
                nu = find(adj(u, (u + 1):n)) + u;
                m = numel(nu);
                if m < 2, continue; end
                for i = 1:(m - 1)
                    v = nu(i);
                    zs = nu((i + 1):m);
                    zs = zs(adj(v, zs));
                    if ~isempty(zs)
                        nz = numel(zs);
                        tU = [tU; repmat(u, nz, 1)]; %#ok<AGROW>
                        tV = [tV; repmat(v, nz, 1)]; %#ok<AGROW>
                        tZ = [tZ; zs(:)]; %#ok<AGROW>
                    end
                end
            end
            if isempty(tU)
                e_uv = []; e_uz = []; e_vz = [];
            else
                e_uv = edge_id_mat(sub2ind([n, n], tU, tV));
                e_uz = edge_id_mat(sub2ind([n, n], tU, tZ));
                e_vz = edge_id_mat(sub2ind([n, n], tV, tZ));
            end
        end

        t_cnt = numel(e_uv);
        if t_cnt > 0
            % Sort each triangle's 3 edge IDs descending so col(1) = entering max edge
            T_edges = sort([e_uv, e_uz, e_vz], 2, 'descend');
            [~, t_order] = sortrows(T_edges);
            T_edges = T_edges(t_order, :);

            % Standard Z2 column reduction on d2: C2 -> C1 with exact early exit
            pivot_to_tri = zeros(E, 1);
            reduced_cols = cell(t_cnt, 1);

            dgm1_tmp = zeros(max_possible_pivots + 1, 2);
            b_edges_tmp = zeros(max_possible_pivots + 1, 2);
            d_edges_tmp = zeros(max_possible_pivots + 1, 2);
            cnt1 = 0;
            num_pivots = 0;

            for t = 1:t_cnt
                col = T_edges(t, :);
                det_edge = col(1);
                % Fast path: if det_edge has no pivot yet, col(1) is immediately pivot
                % and birth == death (zero-persistence fill), so zero XOR work needed!
                if pivot_to_tri(det_edge) == 0
                    pivot_to_tri(det_edge) = t;
                    reduced_cols{t} = col;
                    num_pivots = num_pivots + 1;
                    if num_pivots >= max_possible_pivots
                        break;
                    end
                    continue;
                end

                while ~isempty(col)
                    p = col(1);
                    prev_t = pivot_to_tri(p);
                    if prev_t == 0
                        pivot_to_tri(p) = t;
                        num_pivots = num_pivots + 1;
                        birth_val = W_f(p);
                        death_val = W_f(det_edge);
                        if death_val > birth_val + 1e-12
                            cnt1 = cnt1 + 1;
                            dgm1_tmp(cnt1, :) = [birth_val, death_val];
                            b_edges_tmp(cnt1, :) = [U_f(p), V_f(p)];
                            d_edges_tmp(cnt1, :) = [U_f(det_edge), V_f(det_edge)];
                        end
                        break;
                    else
                        % Inline sorted-descending XOR (symmetric difference mod 2)
                        b_col = reduced_cols{prev_t};
                        na = numel(col); nb = numel(b_col);
                        c_new = zeros(1, na + nb);
                        ia = 1; ib = 1; ic = 0;
                        while ia <= na && ib <= nb
                            va = col(ia); vb = b_col(ib);
                            if va > vb
                                ic = ic + 1; c_new(ic) = va; ia = ia + 1;
                            elseif vb > va
                                ic = ic + 1; c_new(ic) = vb; ib = ib + 1;
                            else
                                ia = ia + 1; ib = ib + 1;
                            end
                        end
                        if ia <= na
                            rem_n = na - ia + 1;
                            c_new((ic + 1):(ic + rem_n)) = col(ia:na);
                            ic = ic + rem_n;
                        elseif ib <= nb
                            rem_n = nb - ib + 1;
                            c_new((ic + 1):(ic + rem_n)) = b_col(ib:nb);
                            ic = ic + rem_n;
                        end
                        col = c_new(1:ic);
                    end
                end
                reduced_cols{t} = col;
                if num_pivots >= max_possible_pivots
                    break;
                end
            end

            dgm1 = dgm1_tmp(1:cnt1, :);
            h1_birth_edges = b_edges_tmp(1:cnt1, :);
            h1_death_edges = d_edges_tmp(1:cnt1, :);
        end
    end

    info = struct();
    info.D = D;
    info.scale = rms_scale;
    info.scale_normalized = scale_normalize;
    info.h0_death_edges = h0_death_edges;
    info.h1_birth_edges = h1_birth_edges;
    info.h1_death_edges = h1_death_edges;
end

function [tU, tV, tZ] = find_all_triples(n)
    tri_mat = nchoosek(1:n, 3);
    tU = tri_mat(:, 1);
    tV = tri_mat(:, 2);
    tZ = tri_mat(:, 3);
end
