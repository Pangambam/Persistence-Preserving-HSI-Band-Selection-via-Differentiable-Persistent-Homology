function bc = compute_betti_curve(dgm, grid_eps, add_essential)
% COMPUTE_BETTI_CURVE Evaluates a Betti curve beta_k(eps) from a finite diagram.
%   bc = compute_betti_curve(dgm, grid_eps, add_essential)
%
%   Inputs:
%     dgm           - m x 2 [birth, death] persistence pairs.
%     grid_eps      - 1 x G filtration grid values.
%     add_essential - Logical scalar; true adds 1 for the infinite H0 component.

    if nargin < 3
        add_essential = false;
    end
    bc = zeros(size(grid_eps));
    if add_essential
        bc = bc + 1;
    end
    for i = 1:size(dgm, 1)
        bc = bc + double(grid_eps >= dgm(i, 1) & grid_eps < dgm(i, 2));
    end
end
