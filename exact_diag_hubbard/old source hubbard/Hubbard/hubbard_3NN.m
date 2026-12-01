%%

set(groot,'defaultAxesTickLabelInterpreter','latex');
set(groot,'defaultLegendInterpreter','latex');
set(groot,'defaultTextInterpreter','latex');
set(groot,'defaultAxesFontSize',18);


%
%------------- Generate combinations N choose K
%k = 2;  % number of electrons
%n = k * 2;
%[basis] = genCombo(n,k); % TODO Need a better way; this algo uses
%permutations and blows up quickly--> DONE

% just read the basis
% k = 2;
% basis = load("basis-4-choose-2.txt");

k = 4;
basis = load("basis-8-choose-4.txt");

% k = 8;
% basis = load("basis-16-choose-8.txt");

% k = 16;
% basis = load("basis-32-choose-16.txt");


%%
% Brute Force for finding Hubbard model hamiltonian
numStates = numel(basis);
H = zeros(numStates, numStates); %Hamiltonian
U = 1;
t = 1;
t2 = 1;
t3 = 1;
negMult =0;

for i = 1:numStates
    %---------- --------------------Do the interaction
    %-----------   apply up operators annihilate then create
    pos=1;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+2, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=1;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+2, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    %-----------   apply down operators annihilate then create
    pos=2;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+2, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=2;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+2, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end

    %--------------------NNN----------------------------



%-----------   apply up operators annihilate then create
    pos=1;
    for j = 1:(k-2)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+3, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t2 * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=1;
    for j = 1:(k-2)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+3, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t2 * negMult;
            end
        end
        pos = pos + 2;
    end
    %-----------   apply down operators annihilate then create
    pos=2;
    for j = 1:(k-2)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+3, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t2 * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=2;
    for j = 1:(k-2)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+3, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t2 * negMult;
            end
        end
        pos = pos + 2;
    end


%--------------------NNNN----------------------------

%-----------   apply up operators annihilate then create
    pos=1;
    for j = 1:(k-3)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+4, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t3 * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=1;
    for j = 1:(k-3)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+4, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t3 * negMult;
            end
        end
        pos = pos + 2;
    end
    %-----------   apply down operators annihilate then create
    pos=2;
    for j = 1:(k-3)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+4, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t3 * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=2;
    for j = 1:(k-3)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+4, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t3 * negMult;
            end
        end
        pos = pos + 2;
    end

    %---------- Do the self energy
    tmp = basis(i);
    for e = 1:k
        if(bitget(tmp,2) == 1 && bitget(tmp,1) == 1)
            H(i,i) = H(i,i) + 1;
        end
        tmp = bitshift(tmp,-2);
    end
    H(i,i) = H(i,i) * U; 
end % for all states
%H
%issymmetric(H)
groundState = min(eig(H))

%%


groundState = min(eig(H));
highestState = max(eig(H));

E = eig(H);
u = unique(E);




%%
function [neg,newBasis, isZero] = applyOperator(basis, pos, isAnihilate)
    neg = 1;
    newBasis = 0;

    if(isAnihilate == 1)
        if(bitget(basis,pos) == 1)
            isZero = 0;
            newBasis = bitset(basis,pos, 0);
            neg = 1;
            if(pos > 1 && mod(sum(bitget(basis,1:(pos-1))),2) == 1) %bitAnd is probably faster
                neg = -1;
            end
        else
            isZero = 1;
        end
    else % Create
        if(bitget(basis,pos) == 0)
            isZero = 0;
            newBasis = bitset(basis,pos);
            neg = 1;
            if(pos > 1 && mod(sum(bitget(basis,1:(pos-1))),2) == 1) %bitAnd is probably faster
                neg = -1;
            end
        else
            isZero = 1;
        end
    end    
end
