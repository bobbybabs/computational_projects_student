
set(groot,'defaultAxesTickLabelInterpreter','latex');
set(groot,'defaultLegendInterpreter','latex');
set(groot,'defaultTextInterpreter','latex');

%%
numElec = 6;
filling = 3;
Nx = 3;
Ny = 6;
hoppingParameter = 1;%t

[states, totalMomentum,meshCoords] = genSectors(numElec,Nx, Ny);

%%
%find the Nbr of states in each sectors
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
set(gca,'Ytick',40:1:43)
title ('Momentum sector distribution','FontSize',18)
xticklabels({num2str(meshCoords)})
xtickangle(45)


%%

%-----------------TEST-------------------------- with Yifei appraoch
% qVec =  sortrows(meshCoords);
%    qVec = qVec(2:length(meshCoords),:);
%    qVecRep =  repmat(qVec,[length(meshCoords),1]);
%    numQs = length(qVec);

% --- Create simple Coulomb potential -- to be changed for testing
%qNorm = 1./sum(qVec.^2, 2);
% ---  Zhang Das Sarma
% qNorm = 2 * pi  * e * e * exp(-l.*sqrt(sum(qVec.^2, 2))) * 1./sqrt(sum(qVec.^2, 2))
% build k+q for all k and q values


%--------Instead do like this, Yifei/python code approach

numQs = 12;
delta = 0.001;
kposs = sortrows(meshCoords);
k1 = repelem(meshCoords,12,1);
kpossRep = repmat(kposs,[length(meshCoords),1]);
qVec = k1 - kpossRep;

k1q = mod(k1 + qVec,[Nx,Ny]);
k2q = mod(k1 - qVec,[Nx,Ny]);

%do the mod before or after k1q,k2q to test !
qVec = mod(qVec,[Nx,Ny]);
qNorm = 1./(sum(qVec.^2, 2) + delta);

%Use the same idea as the posisblek1qk2q
%  PossibleqNorm = [qNorm(el1Idx:(el1Idx+numQs-1),:)];
% [~, idx] =ismember(statesVars(:,[elec1 elec2]), PossibK1qK2q,'rows');
% [~, idxPerm] =ismember(statesVars(:,[elec2 elec1]), PossibK1qK2q,'rows');
%  accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);

numEigenValues = 3;
eigenVals = zeros(length(meshCoords), numEigenValues);

% since we are dealing with a two body problem, we select all possible
% electrons combinations Choose(numElect, 2)
kCombos = sortrows(combinator(numElec, 2, 'c'));


kCombos = sortrows(combinator(numElec, 2, 'c'));

k = 1;

curMomentumIdx = ismember(totalMomentum, meshCoords(k,:),'rows');
statesK = states(logical(curMomentumIdx),:) ; % all states for this momentum sector K

% pre allocate the sparse hamiltonian that will be used to create a sparse matrix
hamMatTmp = zeros(ceil(size(statesK,1)^2 * 0.3),3);%to accomodate large number of states
curMaxHamIdx = 0;

i = 1; combo = 1;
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
accumQ= zeros(size(statesVars,1),1);
el1Idx = (find(ismember(meshCoords, statesK(i,elec1),'rows'))-1) * numQs +1;
el2Idx = (find(ismember(meshCoords, statesK(i,elec2),'rows'))-1) * numQs +1;

% first apply to the first electron, and then again the second
PossibK1qK2q = [k2q(el1Idx:(el1Idx+numQs-1),:) k1q(el2Idx:(el2Idx+numQs-1),:)];%pick all k1 +q and k2- q possibilities for given k1,k2
PossibleqNorm = [qNorm(el1Idx:(el1Idx+numQs-1),:)];
[~, idx] =ismember(statesVars(:,[elec1 elec2]), PossibK1qK2q,'rows');
[~, idxPerm] =ismember(statesVars(:,[elec2 elec1]), PossibK1qK2q,'rows');%Since we use combi, permutation of electron momentum can appear(not visible in basis), so we check and * -1
  idx = nonzeros(idx)';%in case they have zeros in them
  idxPerm = nonzeros(idxPerm)';
  accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
% if idx ~=0 && idxPerm ~=0%need this because sometimes idx = 0 or idxPerm =0
%     accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
% elseif idx ~=0 && idxPerm == 0
%     accumQ = accumQ + PossibleqNorm(idx);
% elseif idx ==0 && idxPerm ~= 0
%     accumQ = accumQ - PossibleqNorm(idxPerm);
% end

% again with k1 and k2 inversed(since it's a sum over k1/k2 ,see analytics, there is the inverse)
PossibK1qK2q = [k1q(el1Idx:(el1Idx+numQs-1),:) k2q(el2Idx:(el2Idx+numQs-1),:)];
PossibleqNorm = [qNorm(el1Idx:(el1Idx+numQs-1),:)];
[~, idx] =ismember(statesVars(:,[elec1 elec2]), PossibK1qK2q,'rows');
[~, idxPerm] =ismember(statesVars(:,[elec2 elec1]), PossibK1qK2q,'rows');
  idx = nonzeros(idx)';%in case they have zeros in them
   idxPerm = nonzeros(idxPerm)';
   accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
% if idx ~=0 && idxPerm ~=0%need this because sometimes idx = 0 or idxPerm =0
%     accumQ = accumQ + PossibleqNorm(idx) - PossibleqNorm(idxPerm);
% elseif idx ~=0 && idxPerm == 0
%     accumQ = accumQ + PossibleqNorm(idx);
% elseif idx ==0 && idxPerm ~= 0
%     accumQ = accumQ - PossibleqNorm(idxPerm);
% end
             




%%
%test when changing hamiltonian to Yifei approach
[sparseHam,eigenVals] = Hamiltonian_sectors_test(states, totalMomentum,meshCoords,Nx,Ny,numElec,hoppingParameter);



%%
%wihtout form factors
[sparseHam,eigenVals] = Hamiltonian_sectors(states, totalMomentum,meshCoords,Nx,Ny,numElec,hoppingParameter);


%%
%With form factors at optimum flatness, need to add energy of flatband
t2 = 1;
t1 = 12*t2*sqrt(3/43);
phi = acos(3*sqrt(3/43));
lattice = 1;
[sparseHam,eigenVals] = Hamiltonian_sectors_form(states, totalMomentum,meshCoords,Nx,Ny,numElec,hoppingParameter,lattice,t1,t2,phi);

%%

figure
spy(sparseHam)
title('Hamiltonian matrix of the 12th sector, Coulomb','FontSize',15)

figure
hold on;
for i = 1:Nx*Ny
plot([i-0.25, i+0.25],[eigenVals(i,1), eigenVals(i,1)],'k-','LineWidth',3);
plot([i-0.25 ,i+0.25],[eigenVals(i,2), eigenVals(i,2)],'b+-','LineWidth',3);
plot([i-0.25 ,i+0.25],[eigenVals(i,3),eigenVals(i,3)],'r-','LineWidth',3);
end
set(gca,'ydir','normal');
xlabel('Momentum sector' )
ylabel('Energy')
set(gca,'fontsize',14);
set(gca, 'Xtick',1:size(meshCoords,1))
title('Three lowest levels of energy for each sector, Coulomb')
box on;
xticklabels({num2str(meshCoords)})
xtickangle(45)
legend('First level','Second level','Third level')
legend("Position", [0.68985,0.18176,0.19643,0.12619])