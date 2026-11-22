region(raw,low,383,0,500).
region(raw,medium,767,500,750).
region(raw,high,933,750,1000).
region(cal,low,382,0,500).
region(cal,medium,728,500,750).
region(cal,high,860,750,1000).
cand(700).
stats(700,522,852,351,1).
cand(705).
stats(705,522,852,351,1).
cand(710).
stats(710,529,852,351,3).
cand(715).
stats(715,525,852,351,6).
cand(720).
stats(720,531,852,351,14).
cand(725).
stats(725,546,852,350,20).
cand(730).
stats(730,590,852,349,34).
cand(735).
stats(735,631,853,346,50).
cand(740).
stats(740,699,854,338,68).
cand(745).
stats(745,709,856,332,88).
cand(750).
stats(750,728,860,318,114).
cand(755).
stats(755,728,868,301,133).
cand(760).
stats(760,733,875,283,151).
cand(765).
stats(765,745,882,263,153).
cand(770).
stats(770,752,894,235,146).
cand(775).
stats(775,754,907,213,133).
cand(780).
stats(780,760,924,186,117).
cand(785).
stats(785,759,932,178,98).
cand(790).
stats(790,759,940,171,73).
cand(795).
stats(795,759,943,168,52).
cand(800).
stats(800,758,947,166,26).

% ---- deduction: consistency of every qualitative region ----
violated(V,C) :- region(V,C,Obs,Lo,Hi), Obs < Lo.
violated(V,C) :- region(V,C,Obs,Lo,Hi), Obs >= Hi.
consistent(V) :- region(V,_,_,_,_), not violated(V,_).

% ---- mitigation: choose a HIGH landmark (per mille) ----
1 { pick(T) : cand(T) } 1.
% the landmark may move, the requirement may not: MEDIUM must stay below it, HIGH must reach it
:- pick(T), stats(T,Med,_,_,_), Med >= 750.
:- pick(T), stats(T,_,High,_,_), High < 750.
% robustness: limited boundary mass around the landmark
:- pick(T), stats(T,_,_,_,B), B > 150.
% prefer the smallest escalation load
#minimize { S,T : pick(T), stats(T,_,_,S,_) }.

#show violated/2. #show consistent/1. #show pick/1.
