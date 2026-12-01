function [sparseHam,eigenVals] = Hamiltonian_sectors_test(states, totalMomentum,meshCoords,Nx,Ny,numElec,hoppingParameter)

% -----------------------------------   now that we have [states, totalMomentum, meshCoords], setup some convenience vectors

delta = 0.001;%in case of q = (0,0)
kposs = sortrows(meshCoords);
k1 = repelem(meshCoords,12,1);
kpossRep = repmat(kposs,[length(meshCoords),1]);
qVec = k1 - kpossRep;

k1q = mod(k1 + qVec,[Nx,Ny]);
k2q = mod(k1 - qVec,[Nx,Ny]);

%do the mod before or after k1q,k2q to test !
qVec = mod(qVec,[Nx,Ny]);
qNorm = 1./(sum(qVec.^2, 2) + delta);

numQs = 12;%we do not restrict q

clear k1;
clear qVec;

% storage for the eigenvalues
numEigenValues = 3;
eigenVals = zeros(length(meshCoords), numEigenValues);

% since we are dealing with a two body problem, we select all possible
% electrons combinations Choose(numElect, 2)
kCombos = sortrows(combinator(numElec, 2, 'c'));



% now apply the operators to all states and generate the Hamiltonian

tic %just for time measurement
for k = 1:length(meshCoords) % all momentum sectors
    curMomentumIdx = ismember(totalMomentum, meshCoords(k,:),'rows');
    statesK = states(logical(curMomentumIdx),:) ; % all states for this momentum sector K

    % pre allocate the sparse hamiltonian that will be used to create a sparse matrix
    hamMatTmp = zeros(ceil(size(statesK,1)^2 * 0.3),3);%to accomodate large number of states
    curMaxHamIdx = 0;

    for i = 1:size(statesK,1) % for each state in this momentum sector
        for combo = 1:length(kCombos)  % for each electron pair combination
            elec1 = [(kCombos(combo,1) - 1)*2+1 (kCombos(combo,1) - 1)* 2+2];%indices of e1
            elec2 = [(kCombos(combo,2) - 1)*2+1 (kCombos(combo,2) - 1)* 2+2] ;%indices of e2
            stateIdx = (1:(numElec*2));%since there is kx,ky for each e
            stateIdx([elec1 elec2]) = [];%choose e not affected
            sMatch = all( statesK(:, stateIdx) ==  statesK(i,stateIdx),2);%find all states with unaffected e
            % the possible resulting states for applying the operators
            statesVars = statesK(logical(sMatch),:);

            % remove the current state as a possibility since it never appears as a target state
            idx = all( statesVars(:, :) ==  statesK(i,:),2);
            statesVars(idx,:)=[];

            % ----------------- apply operators
            % convenience vectors
            el1Idx = (find(ismember(meshCoords, statesK(i,elec1),'rows'))-1) * numQs +1;
            el2Idx = (find(ismember(meshCoords, statesK(i,elec2),'rows'))-1) * numQs +1;
             accumQ= zeros(size(statesVars,1),1)
            % first apply to the first electron, and then again the second
            PossibK1qK2q = [k1q(el1Idx:(el1Idx+numQs-1),:) k2q(el2Idx:(el2Idx+numQs-1),:) ];%pick all k1 +q and k2- q possibilities for given k1,k2
            PossibleqNorm = [qNorm(el1Idx:(el1Idx+numQs-1),:)];
            [~, idx] =ismember(statesVars(:,[elec1 elec2]), PossibK1qK2q,'rows');
            [~, idxPerm] =ismember(statesVars(:,[elec2 elec1]), PossibK1qK2q,'rows');  %Since we use combi, permutation of electron momentum can appear(not visible in basis), so we check and * -1                                                                      
             idx = nonzeros(idx)'%in case they have zeros in them
            idxPerm = nonzeros(idxPerm)'
            accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
            % again with k1 and k2 inversed(since it's a sum over k1/k2 ,see analytics, there is the inverse)
            PossibK1qK2q = [k2q(el1Idx:(el1Idx+numQs-1),:) k1q(el2Idx:(el2Idx+numQs-1),:)];
            PossibleqNorm = [qNorm(el1Idx:(el1Idx+numQs-1),:)];
            [~, idx] =ismember(statesVars(:,[elec1 elec2]), PossibK1qK2q,'rows');
            [~, idxPerm] =ismember(statesVars(:,[elec2 elec1]), PossibK1qK2q,'rows');
            idx = nonzeros(idx)';
            idxPerm = nonzeros(idxPerm)';
            accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
            % add to the sparse hamiltonian vector
            hamMatTmp((curMaxHamIdx+1):(curMaxHamIdx+length(accumQ)), :) = [(zeros(length(accumQ),1)+i),  find(ismember(statesK, statesVars, 'rows')), accumQ ];
            curMaxHamIdx = curMaxHamIdx + length(accumQ);

        end % for combi
    end % for states

    % calculate diagonal for this sector(statesK)
    hamMatTmp((curMaxHamIdx+1):(curMaxHamIdx+size(statesK,1)), :) = [(1:size(statesK,1))', (1:size(statesK,1))', (-4 * hoppingParameter * sum(cos(statesK),2))];
    curMaxHamIdx = curMaxHamIdx + size(statesK,1);


    % get the eigenValues
    sparseHam = sparse(hamMatTmp(1:curMaxHamIdx,1),hamMatTmp(1:curMaxHamIdx,2),hamMatTmp(1:curMaxHamIdx,3));%matrix for this sector
    eigenVals(k,:) = eigs(sparseHam, numEigenValues, 'smallestreal').'; % numEigenValues lowest eigenvalues for this secrtor

end % for all momenta
toc

end