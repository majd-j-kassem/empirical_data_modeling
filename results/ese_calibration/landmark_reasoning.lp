region(raw,low,383,0,500).
region(raw,medium,767,500,750).
region(raw,high,933,750,1000).
region(cal,low,382,0,500).
region(cal,medium,727,500,750).
region(cal,high,862,750,1000).
cand(700).
stats(700,529,852,351,1).
cand(705).
stats(705,529,852,351,1).
cand(710).
stats(710,535,852,351,3).
cand(715).
stats(715,531,852,351,6).
cand(720).
stats(720,537,852,351,15).
cand(725).
stats(725,553,853,350,20).
cand(730).
stats(730,596,853,349,37).
cand(735).
stats(735,635,853,346,53).
cand(740).
stats(740,700,855,337,70).
cand(745).
stats(745,711,856,331,90).
cand(750).
stats(750,727,862,315,118).
cand(755).
stats(755,731,869,298,141).
cand(760).
stats(760,733,877,281,153).
cand(765).
stats(765,746,883,260,154).
cand(770).
stats(770,752,896,231,144).
cand(775).
stats(775,756,912,205,130).
cand(780).
stats(780,760,927,183,115).
cand(785).
stats(785,759,934,177,96).
cand(790).
stats(790,759,940,171,69).
cand(795).
stats(795,759,944,167,44).
cand(800).
stats(800,758,948,165,23).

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
