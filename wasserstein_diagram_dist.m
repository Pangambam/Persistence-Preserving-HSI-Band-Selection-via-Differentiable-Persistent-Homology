function [w2_sq, grad_dgm] = wasserstein_diagram_dist(dgm, dgm_ref)
% WASSERSTEIN_DIAGRAM_DIST Exact squared 2-Wasserstein distance between persistence diagrams.
%
%   [w2_sq, grad_dgm] = wasserstein_diagram_dist(dgm, dgm_ref)
%
%   Computes W_2^2(dgm, dgm_ref) including optimal matching to the diagonal
%   {(x, x)}, along with exact subgradients with respect to dgm (m1 x 2).
%   Uses core MATLAB's matchpairs (no external toolboxes required).

    m1 = size(dgm, 1);
    m2 = size(dgm_ref, 1);
    grad_dgm = zeros(m1, 2);

    if m1 == 0 && m2 == 0
        w2_sq = 0.0;
        return;
    elseif m1 == 0
        w2_sq = 0.5 * sum((dgm_ref(:, 2) - dgm_ref(:, 1)) .^ 2);
        return;
    elseif m2 == 0
        diff1 = dgm(:, 2) - dgm(:, 1);
        w2_sq = 0.5 * sum(diff1 .^ 2);
        grad_dgm(:, 1) = -diff1;
        grad_dgm(:, 2) = diff1;
        return;
    end

    % Build (m1 + m2) x (m1 + m2) bipartite assignment cost matrix:
    %   [ C_pt    C_diag1 ]
    %   [ C_diag2   0     ]
    N = m1 + m2;
    C = inf(N, N);

    % Top-left: squared Euclidean distance between diagram points
    db = dgm(:, 1) - dgm_ref(:, 1)';
    dd = dgm(:, 2) - dgm_ref(:, 2)';
    C(1:m1, 1:m2) = db .^ 2 + dd .^ 2;

    % Top-right: point i in dgm matched to its diagonal projection
    diag_cost1 = 0.5 * (dgm(:, 2) - dgm(:, 1)) .^ 2;
    for i = 1:m1
        C(i, m2 + i) = diag_cost1(i);
    end

    % Bottom-left: point j in dgm_ref matched to its diagonal projection
    diag_cost2 = 0.5 * (dgm_ref(:, 2) - dgm_ref(:, 1)) .^ 2;
    for j = 1:m2
        C(m1 + j, j) = diag_cost2(j);
    end

    % Bottom-right: dummy diagonal-to-diagonal pairings (zero cost)
    C((m1 + 1):N, (m2 + 1):N) = 0;

    % Solve exact minimum-cost bipartite matching
    pairs = matchpairs(C, 1e12);
    lin_idx = sub2ind([N, N], pairs(:, 1), pairs(:, 2));
    w2_sq = sum(C(lin_idx));

    % Analytic subgradient wrt each point (b_i, d_i) in dgm
    for p = 1:size(pairs, 1)
        r = pairs(p, 1);
        c = pairs(p, 2);
        if r <= m1
            if c <= m2
                grad_dgm(r, 1) = 2.0 * (dgm(r, 1) - dgm_ref(c, 1));
                grad_dgm(r, 2) = 2.0 * (dgm(r, 2) - dgm_ref(c, 2));
            else
                diff_r = dgm(r, 2) - dgm(r, 1);
                grad_dgm(r, 1) = -diff_r;
                grad_dgm(r, 2) = diff_r;
            end
        end
    end
end
