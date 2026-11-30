function res = cw_fusion(dataDir, featSets, cfg, seed, testIdx)
% CW_FUSION  Score-level fusion of independently trained per-domain networks.
%   res = CW_FUSION(dataDir, featSets, cfg, seed, testIdx)

if nargin < 5, testIdx = []; end

nSets = numel(featSets);
scoresM = cell(1, nSets);
wVal    = zeros(1, nSets);
accSolo = zeros(1, nSets);

for s = 1:nSets
    [Xf, yf] = cw_load(dataDir, featSets{s}, 'FDay');
    [Xm, ym] = cw_load(dataDir, featSets{s}, 'MDay');
    if ~isempty(testIdx)
        Xm = Xm(testIdx, :);
        ym = ym(testIdx);
    end

    
    [trI, vaI] = cw_split(yf, 0.70, seed);

    c = cfg; c.seed = seed;

    % Validation pass - estimates the fusion weight for this domain.
    rv = cw_run(Xf(trI,:), yf(trI), Xf(vaI,:), yf(vaI), c);
    wVal(s) = rv.acc;

    % Cross-day pass - the scores actually fused.
    rm = cw_run(Xf(trI,:), yf(trI), Xm, ym, c);
    scoresM{s} = rm.scores;
    accSolo(s) = rm.acc;

    yTest = ym;
end

% sum rule
Ssum = zeros(size(scoresM{1}));
for s = 1:nSets
    Ssum = Ssum + scoresM{s};
end
Ssum = Ssum / nSets;

% weighted rule 
w = wVal / sum(wVal);
Swgt = zeros(size(scoresM{1}));
for s = 1:nSets
    Swgt = Swgt + w(s) * scoresM{s};
end

[~, predSum] = max(Ssum, [], 1);
[~, predWgt] = max(Swgt, [], 1);

res.accSolo    = accSolo;
res.weights    = w;
res.accSum     = mean(predSum(:) == yTest(:));
res.accWeighted= mean(predWgt(:) == yTest(:));

vs = cw_verify(Ssum, yTest);
vw = cw_verify(Swgt, yTest);
res.eerSum      = vs.EER;
res.eerWeighted = vw.EER;
res.verSum      = vs;
res.verWeighted = vw;
end