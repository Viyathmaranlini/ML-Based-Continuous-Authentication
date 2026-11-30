function [idxA, idxB] = cw_split(y, fracA, rngSeed)
% CW_SPLIT  Stratified random split preserving the per-user sample balance.
%
%   [idxA, idxB] = CW_SPLIT(y, fracA, rngSeed)
%
%   Splits every user's samples independently so that each user contributes
%   the same proportion to both partitions. With only 36 samples per user an
%   unstratified split can easily leave a user under-represented, which
%   distorts the per-user accuracies.


if nargin > 2 && ~isempty(rngSeed)
    rng(rngSeed);
end

users = unique(y);
idxA = [];
idxB = [];

for i = 1:numel(users)
    ui = find(y == users(i));
    ui = ui(randperm(numel(ui)));
    nA = max(1, round(fracA * numel(ui)));
    idxA = [idxA; ui(1:nA)];     %#ok<AGROW>
    idxB = [idxB; ui(nA+1:end)]; %#ok<AGROW>
end

idxA = sort(idxA);
idxB = sort(idxB);
end