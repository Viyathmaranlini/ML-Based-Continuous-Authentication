function res = cw_run(Xtr, ytr, Xte, yte, cfg)
% CW_RUN  Train and evaluate one patternnet configuration.
%   res = CW_RUN(Xtr, ytr, Xte, yte, cfg)

%   cfg fields (all optional, defaults in brackets):
%     .hidden      hidden layer sizes            [10]
%     .trainFcn    training function             ['trainscg']
%     .featIdx     column subset of the features [all]
%     .pcaVar      % variance to retain via PCA  [] = no PCA
%     .valFrac     fraction of Xtr held out for early stopping [0.2]
%     .seed        RNG seed                      [1]
%     .maxEpochs   training epoch cap            [500]


    if ~isfield(cfg,'hidden')    || isempty(cfg.hidden),    cfg.hidden    = 10;         end
    if ~isfield(cfg,'trainFcn')  || isempty(cfg.trainFcn),  cfg.trainFcn  = 'trainscg'; end
    if ~isfield(cfg,'valFrac')   || isempty(cfg.valFrac),   cfg.valFrac   = 0.2;        end
    if ~isfield(cfg,'seed')      || isempty(cfg.seed),      cfg.seed      = 1;          end
    if ~isfield(cfg,'maxEpochs') || isempty(cfg.maxEpochs), cfg.maxEpochs = 500;        end
    if ~isfield(cfg,'pcaVar'),   cfg.pcaVar = [];  end

    % optional feature subset 
    if isfield(cfg,'featIdx') && ~isempty(cfg.featIdx)
        Xtr = Xtr(:, cfg.featIdx);
        Xte = Xte(:, cfg.featIdx);
    end

    % train / validation split, computed BEFORE any fitting 
    [trIdx, vaIdx] = cw_split(ytr, 1 - cfg.valFrac, cfg.seed);
    Xfit = Xtr(trIdx, :); % the only rows preprocessing may look at

     vTr  = var(Xfit, 0, 1); 
     keep = vTr > eps;  

    % drop constant features (fitted on the training rows only) 
    if ~any(keep)
        error('cw_run:noFeatures', 'All features are constant in the training set.');
    end
    Xtr  = Xtr(:, keep);
    Xte  = Xte(:, keep);
    Xfit = Xfit(:, keep);
    res.nDropped = sum(~keep);

    % z-score normalization, fitted on the training rows only
    % mapstd works on rows = variables, so matrices are transposed here and
    % stay in features x samples orientation for the rest of the function.
    [~, ps] = mapstd(Xfit');
    Ptr     = mapstd('apply', Xtr', ps);
    Pte     = mapstd('apply', Xte', ps);

    % optional PCA, also fitted on the training rows only
    if ~isempty(cfg.pcaVar)
        [coeff, ~, ~, ~, explained, mu] = pca(Ptr(:, trIdx)');
        nComp = find(cumsum(explained) >= cfg.pcaVar, 1, 'first');
        if isempty(nComp), nComp = size(coeff,2); end
        Ptr = ((Ptr' - mu) * coeff(:, 1:nComp))';
        Pte = ((Pte' - mu) * coeff(:, 1:nComp))';
        res.nComp = nComp;
    else
        res.nComp = size(Ptr,1);
    end

    % one-hot targets
    nClass = 10;
    Ttr = full(ind2vec(ytr', nClass));

    % build and train
    rng(cfg.seed);
    net = patternnet(cfg.hidden, cfg.trainFcn);

    net.divideFcn = 'divideind';
    net.divideParam.trainInd = trIdx(:)';
    net.divideParam.valInd   = vaIdx(:)';
    net.divideParam.testInd  = [];

    net.trainParam.showWindow  = false;
    net.trainParam.showCommandLine = false;
    net.trainParam.epochs = cfg.maxEpochs;

    [net, tr] = train(net, Ptr, Ttr);

    % evaluate on the held-out test set 
    Yte = net(Pte);
    [~, pred] = max(Yte, [], 1);
    pred = pred(:);

    res.acc      = mean(pred == yte(:));
    res.pred     = pred;
    res.scores   = Yte;          % 10 x N softmax outputs, used for FAR/FRR/EER
    res.conf     = confusionmat(yte(:), pred, 'Order', 1:nClass);
    res.epochs   = tr.best_epoch;
    res.perUser  = arrayfun(@(u) mean(pred(yte==u) == u), 1:nClass);
    res.cfg      = cfg;
end
