set(groot,'defaultAxesTickLabelInterpreter','latex');
set(groot,'defaultLegendInterpreter','latex');
set(groot,'defaultTextInterpreter','latex');
set(groot,'defaultAxesFontSize',12);
%% 

%==============================================
%         TODO LIST
%
%   1. ParFor the sectors.... no need to serialize the sectors; simple to do
%   2. Go from index array for states to binary strings (like basic Hubbard).... isMember() on arrays slows down the code significantly 
%   3. Use Ints instead of doubles for space spacings (excluding the very small qNorm array)
%==============================================

% ---------------- Provide fundamental parameters and create the states

% numElec = 4;
% filling = 3;
% Nx = 3;
% Ny = 4;

% numElec = 2;
% filling = 3;
% Nx = 2;
% Ny = 3;

numElec = 6;
filling = 3;
Nx = 2;
Ny = 9;

% numElec = 8;
% filling = 3;
% Nx = 4;
% Ny = 6;

hoppingParameter = 1; % aka  "t"


[states, totalMomentum, meshCoords] = genSectors(numElec, Nx, Ny);
% states ---- all the states for all sectors
% totalMomentum ---- array of momentum per state 
% meshCoords ----- convenience vector of the point-coords in momentum space 


%% 

% -------------------------  Plot the state count per sector

NbrAppear = zeros(1,size(meshCoords,1));
for i = 1:size(meshCoords,1)  
    NbrAppear(i) = sum(ismember(totalMomentum, meshCoords(i,:),'rows')); 
end

%Plot the result 
figure
plot(NbrAppear,'bo--','Markersize',8,'LineWidth',2)
set(gca, 'Xtick',1:size(meshCoords,1))
xlabel('Momentum sector' )
ylabel('Number of appearances')
set(gca,'Fontsize',14)
title ('Momentum sector distribution','FontSize',18)
xticklabels({num2str(meshCoords)})
xtickangle(45)

clear NbrAppear;
%% 

% -----------------------------------   now that we have [states, totalMomentum, meshCoords], setup some convenience vectors

% the q vector is the same as meshCoords but without (0,0)
    qVec =  sortrows(meshCoords);
    qVec = qVec(2:length(meshCoords),:);
    qVecRep =  repmat(qVec,[length(meshCoords) 1]);
    numQs = length(qVec); 
   
     %----------------------- Create simple Coulomb potential  
     qNorm = 1./sum(qVec.^2, 2);
     % ---------------------------------- End of simple Coulomb potential

    % Create a intra-layer Coulomb interaction
%     L = 1;
%     E2 = 1;
%     q = vecnorm(qVec,2, 2);
%     qNorm = 2 * pi * E2 * exp(-L * q) ./ q;
    % ---------------------------------- End of intra-layer Coulomb interaction

     % build k+q for all k and q values
     k1 = repelem(meshCoords,numQs,1);
     k1q  = k1 + qVecRep;
     k1q = [mod(k1q(:,1),Nx) mod(k1q(:,2),Ny)];
     [~,k1idx] = ismember( k1q, meshCoords,'rows');

     % build k-q
     k2 = repelem(meshCoords,numQs,1);
     k2q  = k2 - qVecRep;
     k2q = [mod(k2q(:,1),Nx) mod(k2q(:,2),Ny)];
     [~,k2idx] = ismember( k2q, meshCoords,'rows');

     clear k1;
     clear k2;
     clear k1q;
     clear k2q;
     clear qVec;
     clear qVecRep;

     % storage for the eigenvalues
     numEigenValues = 3; 
     eigenVals = zeros(length(meshCoords), numEigenValues);

    % since we are dealing with a two body problem, we select all possible
    % electrons combinations Choose(numElect, 2)
    kCombos = sortrows(combinator(numElec, 2, 'c'));

     %preallocate target state containers
     targetStates = zeros(numQs, numElec);
     origTargetStates = zeros(numQs, numElec);


%% 

% now apply the operators to all states and generate the Hamiltonian

tic

for k = 1:length(meshCoords) % all momenta    
    curMomentumIdx = ismember(totalMomentum, meshCoords(k,:),'rows');
    statesK = states(logical(curMomentumIdx),:) ; % all states for this momentum sector K 

    
    % pre-allocate the sparse hamiltonian that will used to create a sparse() matrix 
    % this could be done once only
    hamMatTmp = zeros(ceil(size(statesK,1)^2 * 0.3),3); 
 
    % start from scratch into out temp Ham vector
    curMaxHamIdx = 0;

    % accummulation container for the momentum changes
    numStates = size(statesK,1);
    accumQ= zeros(numStates,1);
     
    for i = 1:numStates % for each state in this momentum sector
       accumQ(:) = 0; % reset accumulated momentum changes
       origTargetStates = repelem(statesK(i,:),numQs,1); % list of states for this sector

        for combo = 1:length(kCombos)  % for each electron pair combination 
            % get electron locations
            elec1Pos = kCombos(combo,1);
            elec2Pos = kCombos(combo,2);
            
            % ----------------- apply operators on the possible permutations           
            % convenience vectors for collecting momentum changes
            el1IdxStart = (statesK(i,elec1Pos)-1)*numQs +1;
            el1IdxEnd = el1IdxStart + numQs -1;
            el2IdxStart = (statesK(i, elec2Pos)-1)*numQs +1;
            el2IdxEnd = el2IdxStart + numQs -1;

            % Create electrons             
            targetStates = origTargetStates;
            targetStates(:, elec1Pos) = k1idx(el1IdxStart:el1IdxEnd,:);
            targetStates(:, elec2Pos) = k2idx(el2IdxStart:el2IdxEnd,:);
            targetStates = sort(targetStates,2); %sort row-wise, as are the statesK
            % now compare to sector states and K changes  
            [exists, idx] =ismember (targetStates, statesK, 'rows');
            accumQ =  accumQ + accumarray(idx(exists),qNorm(exists), [numStates 1]);
             
            % Create electrons             
            targetStates = origTargetStates; %reset
            targetStates(:, elec1Pos) = k2idx(el1IdxStart:el1IdxEnd,:); 
            targetStates(:, elec2Pos) = k1idx(el2IdxStart:el2IdxEnd,:);
            targetStates = sort(targetStates,2);
            % now compare to sector states and K changes  
            [exists, idx] =ismember (targetStates, statesK, 'rows');
            accumQ =  accumQ + accumarray(idx(exists),qNorm(exists), [numStates 1]);

        end % for combo

        % ---  add to the sparse hamiltonian vector for the current state
        % note that we are adding a diagonal here; not needed and should be removed
        elemIdxToAdd = find(accumQ); % get the non-zero values
        lenToAdd = length(elemIdxToAdd);
        hamMatTmp((curMaxHamIdx+1):(curMaxHamIdx+lenToAdd), :) = [(zeros(lenToAdd,1)+i)  elemIdxToAdd accumQ(elemIdxToAdd)];
        curMaxHamIdx = curMaxHamIdx + lenToAdd;   
   end % for states 
   
    % calculate diagonal ---- seemingly this kills degeneracies
%     hamMatTmp((curMaxHamIdx+1):(curMaxHamIdx+size(statesK,1)), :) = [(1:size(statesK,1))' (1:size(statesK,1))' (-4 * hoppingParameter * sum(cos(statesK),2))];
%     hamMatTmp((curMaxHamIdx+1):(curMaxHamIdx+size(statesK,1)), :) = [(1:size(statesK,1))' (1:size(statesK,1))' (-4 * hoppingParameter * sum(cos(statesK),2))];
%     curMaxHamIdx = curMaxHamIdx + size(statesK,1); 


    % get the eigenValues
    sparseHam = sparse(hamMatTmp(1:curMaxHamIdx,1),hamMatTmp(1:curMaxHamIdx,2),hamMatTmp(1:curMaxHamIdx,3));
    sparseHam = sparseHam + (sparseHam'); % ensures that we avoid tiny imaginary parts in the resulting eigenvalues

   eigenVals(k,:) = eigs(sparseHam, numEigenValues, 'smallestreal').'; % numEigenValues lowest eigenvalues
    
   %  [curMaxHamIdx/ (size(statesK,1)^2)  curMaxHamIdx/maxHamIdx] 
    % [sparsity hamMatTmp-occupation]   sparsity = 5%     hamMatTmp-occupation = 88% 
 end % for all momenta
 toc

% spy(sparseHam)
%% 


figure
hold on;
for i = 1:Nx*Ny
    plot([i-0.25, i+0.25],[eigenVals(i,1), eigenVals(i,1)],'k+-','LineWidth',3);
    plot([i-0.25 ,i+0.25],[eigenVals(i,2), eigenVals(i,2)],'b-','LineWidth',3);
    plot([i-0.25 ,i+0.25],[eigenVals(i,3),eigenVals(i,3)],'r-','LineWidth',3);
end
set(gca,'ydir','normal');
xlabel('Momentum sector' )
ylabel('Energy')
set(gca,'fontsize',14);
set(gca, 'Xtick',1:size(meshCoords,1))
title(['Three lowest levels of energy for each sector,' ,newline,'using Coulomb'],'FontSize',15)
box on;
xticklabels({num2str(meshCoords)})
xtickangle(45)
legend('First level','Second level','Third level')


%% 

function [gridCombi, totalMomentum, meshCoords] = genSectors(numElec,Nx, Ny)
    
    % permutations without replacement: no two electrons on the same K space point,and distinguish electrons
    % effectively, we provide a set of permutations of the points in K
    % where the points are indexed from 1 to (Nx * Ny)
    %gridCombi = sortrows(combinator(Nx * Ny, numElec, 'p')); 

    % Here we use combinations without replacement: no two electrons on the same K space point,and cannot distinguish electrons
     gridCombi = sortrows(combinator(Nx * Ny, numElec, 'c')); 
    
    %binary states
   % binStates = unint32(sum(2.^(gridCombi(:,:)-1),2));

    %Get a set of coords in K space
    [xx, yy] = meshgrid(0:(Nx-1),0:(Ny-1));
    meshCoords = [xx(:), yy(:)];

    % ***********  This is the only bit of code that is hardcoded to the number of electrons... could write a loop here
    % kx, kx for each electron in order kx1,ky1,kx2,ky2,etc
    if numElec == 2         
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)]; % ****hardcoded for two electrons
    elseif numElec == 4
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)];% ****hardcoded for four electrons
    elseif numElec == 5
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:) meshCoords(gridCombi(:,5),:)];
    elseif numElec == 6
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)  meshCoords(gridCombi(:,5),:) meshCoords(gridCombi(:,6),:)];
    elseif numElec == 8
        states = [meshCoords(gridCombi(:,1),:) meshCoords(gridCombi(:,2),:)  meshCoords(gridCombi(:,3),:)  meshCoords(gridCombi(:,4),:)  meshCoords(gridCombi(:,5),:) meshCoords(gridCombi(:,6),:) meshCoords(gridCombi(:,7),:) meshCoords(gridCombi(:,8),:)];
    else
        error('Not configured for %d electrons\n',numElec);
    end

    % Find the total momentum in Kx and Ky for a given filling
    kxInd = 1:2:(numElec *2);
    kyInd = 2:2:(numElec *2);
    totalMomentum = [mod(sum(states(:, kxInd),2),Nx) mod(sum(states(:, kyInd),2),Ny)];

 end



