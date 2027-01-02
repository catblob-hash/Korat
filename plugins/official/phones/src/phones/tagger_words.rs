//! What English words can be: lists written by hand, and what their endings and their relatives in the dictionary say.

use super::lexicon::Lexicon;
use super::tagger::{Kind, Sentence};
use std::collections::HashMap;
use std::sync::LazyLock;

/// "NN-0.5": a kind's name and its weight, a natural logarithm.
pub fn weighed(s: &str) -> (&str, f32) {
    // (names may have a digit's sign in them: "-" itself is no kind)
    let at = s.char_indices().skip(1).find(|(_, c)| c.is_ascii_digit() || *c == '-').map_or(s.len(), |(i, _)| i);
    (&s[..at], if at == s.len() { 0.0 } else { s[at..].parse().expect("a number") })
}

/// Words of grammar, all they can be.
const CLOSED: &str = "
the|DT
a an|DT NN-6
this|DT DP-0.7 RB-5
these those|DT DP-0.9
that|INS-0.7 WDT-1.3 DT-1.6 DP-1.2 RB-5
every each another|DT
no|DT UH-2 RB-4
some any|DT DP-1.1 RB-4.5
all both|DT-0.5 PDT-0.7 DP-0.8 RB-3
half|NN-0.7 PDT-0.8 DT-1.5 RB-2 JJ-2.5
such|JJ-0.5 PDT-1.2
either neither|DT-0.7 CC-0.8 RB-1.5 DP-2
quite rather|RB PDT-2.5
i|PRS NN-5
he she we they|PRS
me him us them|PRO
you it|PRS-0.6 PRO-0.8
her|PP$-0.4 PRO-1.1
myself yourself himself herself itself ourselves yourselves themselves oneself|PRO
one|CD-0.4 NN-1.2 PRS-3.8
mine yours hers ours theirs|PRO-0.3 PRS-1.5 NN-4
my your our their its|PP$
his|PP$ PRO-3
who whom|WP
whoever whomever|WP
what|WP-0.3 WDT-1.5
whatever|WDT-0.7 WP-0.7 RB-2
which whichever|WDT
whose|WP$
when where why how|WRB
whenever wherever however|RB-0.5 WRB-1.2
there|EX-0.7 RB-0.7
and or but nor|CC
& n|CC
plus|CC-0.7 IN-1 NN-1.5 JJ-2
yet|RB-0.3 CC-1.5
so|RB-0.4 INS-0.9 CC-5
to|TO-0.1 IN-1.3
of|IN
in|IN-0.05 RP-3 RB-4.5
on|IN-0.1 RP-2.2 RB-3.5
at from into with without during within among amongst upon toward towards via per versus vs vs. onto beside throughout despite amid amidst regarding concerning including except unlike|IN
for|IN-0.05 INS-4
by|IN-0.03 RP-4.5 RB-4.5
about|IN-0.4 RB-1.1 RP-4
over|IN-0.4 RP-1.5 RB-2 JJ-4
under|IN-0.1 RB-3 JJ-5
through|IN-0.15 RP-2.2 RB-3 JJ-5
across against|IN-0.05 RB-4 RP-4
along|IN-0.6 RP-1.4 RB-1.8
around|IN-0.5 RP-1.6 RB-1.3
behind beneath beyond above below|IN-0.3 RB-1.5 JJ-4 NN-5
between besides|IN-0.1 RB-3
near|IN-0.3 JJ-1.8 RB-2.5
outside|IN-0.6 RB-1.2 JJ-2 NN-2.5
off|RP-0.7 IN-0.8 RB-2 JJ-3
up|RP-0.4 RB-1.5 IN-2 JJ-4.5
down|RP-0.6 RB-0.9 IN-2 JJ-4 NN-5
out|RP-0.5 RB-1.4 IN-1.6 JJ-4.5
away|RB-0.2 RP-1.8
back|RB-0.4 NN-1.3 JJ-2.3 RP-2.5 VB-4
as|INS-0.5 IN-0.9 RB-1.8
like|IN-0.4 VB-1.2 VBP-1.2 UH-3.5 INS-2 JJ-4 RB-4.5 NN-4.5
than|IN-0.4 INS-1
if because although though unless whereas whether since while until till once lest|INS-0.2 IN-2
before after|INS-0.7 IN-0.7 RB-2.8
'cause cause cos coz 'cos cuz|INS-0.7 NN-0.9 VB-1.5 VBP-2
till|IN-0.5 INS-0.8
not n't nt never ever always often sometimes usually already still soon perhaps maybe also too very really just even almost nearly again now then here thus hence therefore moreover furthermore nevertheless nonetheless otherwise instead indeed quite somewhat somehow anyway meanwhile afterwards afterward beforehand forever everywhere anywhere nowhere somewhere elsewhere seldom rarely hardly barely twice thrice twofold together apart aside abroad ashore downtown upstairs downstairs overnight nowadays altogether anymore likewise alike aloud ahead forward forth backwards forwards upwards downwards inwards outwards sideways halfway namely ago perforce|RB
only|RB-0.2 JJ-1.6
well|RB-0.3 UH-1.5 NN-3 JJ-3
right|JJ-0.8 RB-0.9 NN-1.3 UH-2.5 VB-5
even|RB VB-5 JJ-4
later|RB-0.4 JJ-1.4 RBR-1.5
earlier|RBR-0.5 JJ-1.2 RB-1
much|JJ-0.7 RB-0.7
more|JJR-0.7 RBR-0.7
most|RBS-0.8 JJS-0.7
less|JJR-0.9 RBR-0.7 IN-4
least|JJS-0.6 RBS-0.8
many few several|JJ-0.1 DP-1.6
little|JJ-0.3 RB-1.7
enough|JJ-0.7 RB-0.8 NN-2.5
own|JJ-0.1 VB-2.5 VBP-2.2
other|JJ-0.1 NN-3
others|NNS
else|RB-0.1 JJ-2
same|JJ
last next|JJ-0.1 RB-2.2 NN-4 IN-4.5
first second third|JJ-0.3 RB-1.4 NN-2.2
today tomorrow yesterday tonight|NN
nothing something anything everything someone somebody anyone anybody everyone everybody nobody none|NN
yes yeah yep nope okay ok hey hi hello oh ah uh um wow oops ouch hmm huh ha haha lol please thanks alas bye goodbye welcome sorry cheers congratulations congrats damn gosh gee bravo|UH-0.3 NN-3 JJ-2.5 RB-3
please|UH-0.3 VB-2.5 VBP-3 RB-1.5
thanks|NNS-0.4 UH-1.2 VBZ-4.5
thank|VBP-0.3 VB-1.2
welcome|JJ-0.7 UH-1.2 VB-1.3 NN-2 VBP-3
be|BE
am are|BEP
're 'm|BEP
m|BEP-1 NN-1
is|BEZ
was were|BED
been|BEN
being|BEG-0.2 NN-2.5
have|HV-0.8 HVP-0.7
've ve|HVP-0.3 HV-1.2
has|HVZ
had|HVD-0.4 VBN-2
having|VBG
do|DOP-0.6 DO-0.9 NN-6
does|DOZ
did|DOD
done|VBN-0.1 JJ-2.5
doing|VBG
ai|BEP
can could will would shall should may might must ca wo sha 'll ll|MD
can|MD NN-4.5
will|MD NN-3.7
might|MD NN-4
may|MD NNP-6
must|MD NN-5
need|VBP-0.9 VB-0.9 NN-1.1 MD-3.5
dare|VB-1 VBP-1 MD-2 NN-3
ought|MD
'd|MD-0.5 HVD-1.2
d|MD-1 HVD-1.7 NN-2
let|VB-0.2 VBD-2 VBN-2 VBP-2.5
gon|VBG
na|TO
ta|TO
got|VBD-0.5 VBN-0.8
gotten|VBN
o'clock|RB
etc etc.|FW
a.m. p.m. am pm|RB-0.5 NN-0.7 BEP-0.6
i.e. e.g.|RB
two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion zero dozen|CD NN-3
hundreds thousands millions billions dozens tens|NNS
according due|VBG-0.5 JJ-1 IN-1
";

/// Words with a weight for each thing they can be, the likeliest first. Verbs stand with VB, which is their present as well.
const OPEN: &str = "
present|JJ-0.9 NN-1.4 VB-1.5 RB-5
record|NN-0.3 VB-1.6 JJ-3
live|VB-0.5 JJ-1.2 RB-2.3
lives|NNS-0.7 VBZ-0.7
read|VB-0.9 VBD-1.1 VBN-1.2 NN-4
close|VB-1 JJ-0.8 RB-1.2 NN-2.3
closer|JJR-0.6 RBR-0.9 NN-3.5
use|NN-0.7 VB-0.7
used|VBN-0.6 VBD-0.7 JJ-2.7
content|NN-0.2 JJ-2.4 VB-5
contents|NNS
object|NN-0.2 VB-2.2
subject|NN-0.4 JJ-1.4 VB-2.6
project|NN-0.1 VB-3
minute|NN-0.1 JJ-3.4
minutes|NNS
desert|NN-0.2 VB-2.6
wind|NN-0.2 VB-2.6
winds|NNS-0.2 VBZ-2.4
tear|NN-0.6 VB-1
tears|NNS-0.1 VBZ-3
wound|NN-0.3 VB-3 VBD-1.8 VBN-1.8
excuse|NN-0.6 VB-0.8
abuse|NN-0.2 VB-2
house|NN-0.05 VB-3.2
houses|NNS-0.2 VBZ-2.3
separate|JJ-0.5 VB-1.1
perfect|JJ-0.1 VB-2.7
estimate|NN-0.6 VB-0.9
estimates|NNS-0.5 VBZ-1.3
increase|NN-0.6 VB-0.8
decrease|NN-0.6 VB-0.8
import|NN-0.7 VB-0.8
export|NN-0.6 VB-1
produce|VB-0.15 NN-2.4
progress|NN-0.1 VB-2.4
protest|NN-0.5 VB-1.1
permit|NN-0.8 VB-0.6
rebel|NN-0.4 VB-1.8 JJ-2.2
refuse|VB-0.1 NN-2.8
reject|VB-0.1 NN-3
refund|NN-0.4 VB-1.2
suspect|NN-0.7 VB-0.8 JJ-2.5
insult|NN-0.5 VB-1.1
insert|VB-0.4 NN-1.4
extract|NN-0.8 VB-0.7
exploit|VB-0.4 NN-1.4
exploits|NNS-0.4 VBZ-1.2
invite|VB-0.1 NN-3
upset|JJ-0.6 VB-1.4 NN-1.7 VBN-1.3 VBD-1.6
transport|NN-0.2 VB-1.8
transfer|NN-0.5 VB-0.9
transform|VB-0.05 NN-3
contract|NN-0.15 VB-2.4
contrast|NN-0.2 VB-2
conflict|NN-0.1 VB-2.8
conduct|VB-0.6 NN-0.9
convert|VB-0.3 NN-1.6
convict|VB-0.8 NN-0.8
contest|NN-0.3 VB-1.6
console|NN-0.4 VB-1.5
compound|NN-0.3 JJ-1.9 VB-2.3
compact|JJ-0.4 NN-1.4 VB-2.7
combine|VB-0.2 NN-2
compress|VB-0.2 NN-2.2
construct|VB-0.5 NN-1.1
converse|VB-0.8 NN-1 JJ-1.4
confines|NNS-0.1 VBZ-2.7
defect|NN-0.4 VB-1.3
delegate|NN-0.6 VB-1
deliberate|JJ-0.4 VB-1.3
discount|NN-0.3 VB-1.7
discharge|NN-0.5 VB-1.1
discard|VB-0.3 NN-1.8
document|NN-0.2 VB-1.9
duplicate|JJ-0.7 VB-1.1 NN-1.3
elaborate|JJ-0.5 VB-1
entrance|NN-0.02 VB-4.5
escort|NN-0.4 VB-1.2
fragment|NN-0.1 VB-2.8
graduate|NN-0.5 JJ-1.4 VB-1.3
implement|VB-0.3 NN-1.7
impact|NN-0.15 VB-2.1
incline|NN-0.4 VB-1.4
initiate|VB-0.2 NN-2
intimate|JJ-0.3 VB-2 NN-2.7
invalid|JJ-0.2 NN-1.3
moderate|JJ-0.3 VB-1.8 NN-2.7
overall|JJ-0.5 RB-1
perfume|NN-0.05 VB-3.5
subordinate|JJ-0.7 NN-0.9 VB-1.8
supplement|NN-0.4 VB-1.3
survey|NN-0.1 VB-2.7
affect|VB-0.02 NN-4.5
effect|NN-0.05 VB-3.7
appropriate|JJ-0.05 VB-3.6
approximate|JJ-0.5 VB-1.2
associate|NN-0.7 VB-1 JJ-1.4
associates|NNS-0.3 VBZ-1.7
alternate|JJ-0.3 VB-1.7 NN-2.8
aggregate|JJ-0.7 NN-0.9 VB-1.7
articulate|VB-0.5 JJ-1.1
attribute|NN-0.7 VB-0.8
attributes|NNS-0.3 VBZ-1.6
advocate|NN-0.4 VB-1.2
advocates|NNS-0.3 VBZ-1.5
addict|NN-0.03 VB-4.5
animate|VB-0.6 JJ-1
coordinate|VB-0.5 NN-1.3 JJ-2
degenerate|JJ-0.6 VB-1.2 NN-2.2
desolate|JJ-0.05 VB-4
diffuse|VB-0.6 JJ-1
syndicate|NN-0.2 VB-2
predicate|NN-0.2 VB-1.9
precipitate|VB-0.6 NN-1.1 JJ-2.3
postulate|VB-0.6 NN-1
legitimate|JJ-0.05 VB-4
learned|VBD-0.6 VBN-0.9 JJ-2.6
mouth|NN-0.02 VB-4.5
bow|NN-0.4 VB-1.4
row|NN-0.1 VB-3.5
sow|VB-0.6 NN-1
bass|NN-0.2 JJ-1.8
dove|NN-0.2 VBD-1.8
incense|NN-0.2 VB-2
intrigue|NN-0.4 VB-1.4
lead|VB-0.7 NN-0.8 JJ-1.8
led|VBD-0.5 VBN-0.8 NN-3
august|NNP-0.1 JJ-4.5
polish|JJ-1 NN-1 VB-1.5
sake|NN
resume|VB-0.1 NN-2.2
resumes|VBZ-0.2 NNS-1.8
analyses|NNS-0.02 VBZ-4.5
axes|NNS-0.02 VBZ-5
diagnoses|NNS-0.4 VBZ-1.4
buffet|NN-0.1 VB-3
essay|NN-0.02 VB-5
ornament|NN-0.05 VB-3.7
pigment|NN-0.02 VB-5
certificate|NN
segment|NN-0.1 VB-3
warehouse|NN-0.05 VB-4
merchandise|NN-0.05 VB-4
concert|NN-0.01 VB-6
regiment|NN-0.01 VB-6
overdose|NN-0.4 VB-1.3
offset|VB-0.8 VBN-1 NN-1.2 VBD-2 JJ-2.5
overthrow|NN-0.6 VB-0.9
overlap|NN-0.8 VB-0.7
overflow|NN-0.6 VB-0.9
overlook|VB-0.1 NN-2.5
override|VB-0.3 NN-1.5
overhaul|NN-0.5 VB-1.1
download upload|VB-0.6 NN-0.8
replay reboot restart remake rewrite rework reprint relaunch retest reset retake|VB-0.6 NN-0.8
recall|VB-0.4 NN-1.2
uplift|NN-0.5 VB-1
misuse overuse reuse|NN-0.5 VB-1
permits|NNS-0.6 VBZ-0.8
presents|VBZ-0.4 NNS-1.1
produces|VBZ-0.01 NNS-6
progresses|VBZ-0.1 NNS-3
records|NNS-0.2 VBZ-1.9
objects|NNS-0.1 VBZ-2.7
projects|NNS-0.05 VBZ-3.2
rebels|NNS-0.05 VBZ-3.7
rejects|VBZ-0.1 NNS-2.6
suspects|NNS-0.5 VBZ-1
transports|NNS-0.6 VBZ-0.9
uses|VBZ-0.6 NNS-0.8
implant|NN-0.2 VB-1.4
transplant|NN-0.2 VB-1.4
laminate|NN-0.7 JJ-1.6 VB-1.2
consummate|JJ-0.5 VB-0.8
pasty|JJ-0.3 NN-0.9
invert|VB-0.02 NN-4.5
retard|VB-0.3 NN-1.5
moped|NN-0.3 VBD-2
affiliate|NN-0.4 VB-1.5 JJ-2.5
conglomerate|NN-0.1 VB-3.5 JJ-3
correlate|VB-0.3 NN-1.7
isolate|VB-0.2 NN-1.8
deviate|VB-0.1 NN-3
expatriate|NN-0.5 JJ-1.2 VB-2
conscript|NN-0.4 VB-1.3 JJ-2.5
conjugate|NN-0.8 JJ-1 VB-1
consort|NN-0.2 VB-2
buffets|NNS-0.2 VBZ-2.5
confine|VB-0.05 NN-4
entrances|NNS-0.02 VBZ-4.5
undertaking|NN-0.7 VBG-0.8
upsetting|JJ-0.6 VBG-0.7
nominate|VB-0.02 JJ-5
regenerate|VB-0.02 JJ-5
mediate|VB-0.02 JJ-5
radiate|VB-0.02 JJ-5
incorporate|VB-0.02 JJ-5
regress|VB-0.3 NN-1.5
remake|NN-0.4 VB-1.2
relay|NN-0.6 VB-0.9
rewind|VB-0.4 NN-1.4
uptown|RB-0.5 JJ-0.9 NN-1
downhill|RB-0.4 JJ-1.1 NN-2
underground|JJ-0.5 RB-1.3 NN-1.3
nearby|JJ-0.7 RB-0.8
inside|IN-0.6 RB-1.2 NN-2 JJ-2.3
overweight|JJ-0.05 NN-3.5
overhead|JJ-0.8 NN-0.9 RB-1.1
recharge refill refresh redirect restyle|VB-0.4 NN-1.2
refuses|VBZ-0.01 NNS-6
subjects|NNS-0.1 VBZ-3
contracts|NNS-0.1 VBZ-2.7
contrasts|NNS-0.7 VBZ-0.8
conflicts|NNS-0.1 VBZ-2.7
imports|NNS-0.3 VBZ-1.5
exports|NNS-0.3 VBZ-1.5
increases|NNS-0.7 VBZ-0.8
decreases|NNS-0.9 VBZ-0.6
abuses|NNS-0.2 VBZ-2
excuses|NNS-0.2 VBZ-2
documents|NNS-0.2 VBZ-2
implements|NNS-0.7 VBZ-0.8
attends|VBZ
converts|VBZ-0.5 NNS-1
convicts|NNS-0.3 VBZ-1.5
extracts|NNS-0.5 VBZ-1
graduates|NNS-0.3 VBZ-1.5
discounts|NNS-0.3 VBZ-1.8
inserts|VBZ-0.6 NNS-0.8
proceeds|VBZ-0.7 NNS-0.8
supplements|NNS-0.2 VBZ-2
invites|VBZ-0.05 NNS-4
";

/// Verbs that are hardly ever anything else.
const VERBS: &str = "accept accompany accomplish achieve acknowledge acquire adapt add adjust admit adopt advise afford agree allow announce annoy apologize appear apply appoint appreciate approve argue arise arrange arrive ask assemble assert assess assign assist assume assure attach attain attempt attend attract avoid await become beg begin behave believe belong bet bind blame bless blow borrow bother breathe bring broadcast build burn buy calculate carry cease celebrate choose cite claim clarify climb collapse collect come commit communicate compare compete compile complain complete comply compose comprise conceal concede conceive concentrate conclude confirm confuse connect consider consist consult consume contain continue contribute convince cook cope correspond create criticize cry cultivate declare decide defeat defend define delay deliver demonstrate deny depart depend depict derive describe deserve destroy detect determine develop devote die differ dig disagree disappear discover discuss dismiss distinguish distribute dominate donate draw drink drive earn eat elect eliminate embrace emerge emphasize employ enable encounter encourage endure enforce engage enhance enjoy ensure enter entertain establish evaluate examine exceed exclude execute exist expand expect explain explode explore express extend face facilitate fail fall feed feel fetch fight fill find finish fit fix flee fly fold follow forbid force forget forgive form found freeze fulfill gain gather generate get give go govern grab grant grow guess handle hang happen hate hear hesitate hide hire hit hold hope hurt identify ignore illustrate imagine imply impose improve incorporate indicate induce infer inform inherit inhibit injure inspire install integrate intend interact interpret introduce invent invest investigate invoke involve join justify keep kick kill kneel knock know lack laugh launch lay lean learn leave lend lie lift listen lose love maintain make manage marry mean meet mention merge migrate miss modify motivate move murder narrate neglect negotiate notice notify obey observe obtain occupy occur offend offer open operate oppose organize originate overcome owe participate pay perceive perform persuade pick plead pour practise pray predict prefer prepare prescribe preserve prevail prevent proceed proclaim promote prompt pronounce propose protect prove provide publish pull punish purchase pursue push put quit raise reach react realize reassure rebuild receive recognize recommend recover recruit reduce refer reflect refrain regain regard regret reinforce relate relax release rely remain remember remind remove render repair repeat replace reply report represent require rescue resemble reside resign resist resolve respond restore restrict retain retire retrieve reveal ride ring rise run satisfy save say see seek seem select sell send serve settle shake shine shoot show shrink shut sing sink sit sleep smell smile solve speak specify spell spend spread stand stare start starve state stay steal stick stop strengthen strive struggle study submit succeed suffer suggest suit surprise surrender surround survive swear sweep swim take talk teach tell tend think threaten throw tie touch train translate travel treat tremble try turn undergo understand undertake unite update urge utilize vanish vary visit vote wait wake walk want warn wash watch wear weep weigh win wish withdraw wonder work worry write yell yield eat rebuild undo unlock upgrade delete click enable disable type configure deploy debug render encode decode generate";

/// Those of them that are nouns nearly as often, or oftener.
const BOTH: &str = "act address age aim air alarm amount answer appeal approach archive arm arrest attack attempt average award balance ban bank bar base bat battle bear beat bed bend benefit bet bill bite blame blast blend block blow board boat bomb book boost border boss bowl box brake branch brand break breakfast bridge brush budget bug buildup bump burn burst bus button cake call camp campaign care cast catch cause challenge chance change channel charge chart chase chat check claim class clean clock cloud club coach coat code collapse color colour command comment commission comfort compromise concern condition contact control copy core cost count couple course court cover crack crash credit crew crime cross crowd cry cure curve cut cycle damage dance date deal debate debt decline decay delay delight demand deposit design desire detail dialogue diet dish display distance dock dog doubt draft drag drain dream dress drift drill drink drive drop dump dust echo edge effort email end engineer escape event exam example exchange exercise experience experiment eye face fall fan farm fashion father fault favor favour fear feature feed fight figure file fill film finance finger finish fire fish fit fix flash flight float flood floor flow flower fly focus fold force forecast form frame front fruit fuel function fund gain game garden gas gate gift glance glass grade grant grip ground group growth guarantee guard guess guide gun half hand handle harm harvest hate haul head heat help highlight hike hint hit hold hole holiday home hook hope host hour hug human hunt hurry hurt ice idea image index influence interest interview iron issue jam job joke judge juice jump key kick kiss knock label lack lake land laugh launch layer leak lease leave letter level lie lift light limit line link list load loan lock log look loop loss love lunch machine mail man map march mark market mask mass master match matter meal measure memory mention message method milk mind mirror miss mistake mix model monitor mount move murder name need network nose note notice number offer order pace pack package page pain paint pair panic paper parade parent park part pass patch path patient pattern pause peak phone photograph picture piece pilot pin pipe place plan plant plate play plot point poison pool pop position post pound power practice praise press pressure price print process profile profit program programme promise proof puff pull pump punch purchase purpose push question quote race rain raise range rank rate reach reason regard regret rehearsal release remark remains rent repair repeat reply report request rescue research reserve respect response rest result return reveal reverse review reward ride ring rise risk river road rock role roll roof room root round route rule run rush sail sale sample sand scale scan scheme school score scream screen seal search season seat secret section seed sense sentence sequence service set shade shadow shake shape share shelter shift shine ship shock shop shot shoulder show shower sigh sign signal silence sink site size skate ski skill sleep slice slide slip slope smell smile smoke snow soil sort sound soup source space spare spark speed spell spin split sport spot spray spread spring stage staff stamp stand star start state statement station stay steam step stick stock stop store storm story strain stream street strength stress stretch strike string strip stroke structure struggle study style sum supply support surface surge surprise surround swap sweat swim swing switch symbol table talk tank target task taste tax tea team test text thought thread threat throw thumb ticket tie time tip title toast tone tool top toss total touch tour tower town trace track trade traffic trail train transition trap travel treat tree trend trial trick trip trouble trust try tube tune turn twist type value vehicle venture view visit voice volume vote wage wait walk wall war wash waste watch water wave way wear weather web weight wheel whisper win window wing wire wish wonder word work worry worth wrap yard yield zone zoom";

const ADJECTIVES: &str = "able absolute academic active actual acute adequate afraid aggressive alive alone ancient angry annual anxious apparent asleep automatic available aware awful bad basic beautiful best better big bitter black blank blind blonde blue bold brave brief bright brilliant broad broken brown busy calm capable careful cheap chemical chief civil classic clean clear clever cold comfortable common complete complex confident conscious considerable consistent constant convenient cool correct corporate crazy crucial cruel curious current cute daily damp dangerous dark dead deaf dear decent deep dense different difficult digital direct dirty distant distinct double dry dual dull dumb eager early eastern easy economic effective efficient elderly electric elegant empty enormous entire equal essential eternal ethnic evident evil exact excellent exciting exclusive expensive expert explicit external extra extraordinary extreme fair false familiar famous far fast fat favorite favourite federal female fierce final financial fine firm flat fond foreign formal former fortunate fragile free fresh friendly frozen full fun funny further general generous gentle genuine giant glad global golden good gorgeous grand grateful grave gray great green grey gross guilty handsome handy happy hard harsh healthy heavy helpful hidden high historic holy honest horrible hostile hot huge human humble hungry ideal identical ill illegal immediate immense important impossible impressive incredible independent indoor inevitable inner innocent innovative instant intact intelligent intense interesting internal international joint junior just keen key kind large late lazy leading legal liberal likely limited linear local lonely long loose lost loud lovely low loyal lucky mad main major male married massive mature maximum mean medical medium mental mere middle mild military minimum minor missing mixed mobile modern modest moral mutual naked narrow nasty national native natural naval neat necessary negative nervous neutral new nice noble noisy normal northern notable nuclear numerous obvious odd official old open opposite orange ordinary organic original other outdoor outer overseas pale parallel particular passive past patient peaceful perfect permanent personal physical pink plain pleasant plenty polite political poor popular portable positive possible potential powerful practical precise pregnant premium previous primary prime prior private probable professional proper proud public pure purple quick quiet random rapid rare raw ready real realistic reasonable recent red regional regular related relative relevant reliable religious remote rich ridiculous right rigid romantic rough round royal rude rural sacred sad safe scared scientific secret secure selfish senior sensible sensitive serious severe sexual shallow sharp short shy sick significant silent silly similar simple single skilled slight slim slow small smart smooth social soft solar sole solid sorry sour southern special specific spiritual splendid square stable standard steady steep stiff still straight strange strict strong stupid subtle successful sudden sufficient suitable super superb superior sure surprised sweet swift tall technical temporary tender terrible thick thin thirsty tight tiny tired top total tough traditional tremendous tropical true typical ugly ultimate unable unique universal unknown unusual upper urban urgent useful usual vague valid valuable various vast verbal vertical very viable visible visual vital vivid warm weak wealthy weird western wet white whole wicked wide wild willing wise wonderful wooden worse worst worth worthy wrong yellow young";

/// Past forms that no ending tells: present, past, participle.
const IRREGULAR: &str = "arise arose arisen,awake awoke awoken,bear bore borne,beat beat beaten,become became become,begin began begun,bend bent bent,bet bet bet,bind bound bound,bite bit bitten,bleed bled bled,blow blew blown,break broke broken,breed bred bred,bring brought brought,broadcast broadcast broadcast,build built built,burst burst burst,buy bought bought,cast cast cast,catch caught caught,choose chose chosen,cling clung clung,come came come,cost cost cost,creep crept crept,cut cut cut,deal dealt dealt,dig dug dug,draw drew drawn,drink drank drunk,drive drove driven,eat ate eaten,fall fell fallen,feed fed fed,feel felt felt,fight fought fought,find found found,flee fled fled,fling flung flung,fly flew flown,forbid forbade forbidden,forget forgot forgotten,forgive forgave forgiven,freeze froze frozen,get got got,give gave given,go went gone,grind ground ground,grow grew grown,hang hung hung,hear heard heard,hide hid hidden,hit hit hit,hold held held,hurt hurt hurt,keep kept kept,kneel knelt knelt,know knew known,lay laid laid,leave left left,lend lent lent,let let let,lie lay lain,light lit lit,lose lost lost,make made made,mean meant meant,meet met met,mistake mistook mistaken,overcome overcame overcome,pay paid paid,put put put,quit quit quit,rebuild rebuilt rebuilt,rid rid rid,ride rode ridden,ring rang rung,rise rose risen,run ran run,say said said,see saw seen,seek sought sought,sell sold sold,send sent sent,set set set,shake shook shaken,shed shed shed,shine shone shone,shoot shot shot,show showed shown,shrink shrank shrunk,shut shut shut,sing sang sung,sink sank sunk,sit sat sat,sleep slept slept,slide slid slid,speak spoke spoken,speed sped sped,spend spent spent,spin spun spun,spit spat spat,split split split,spread spread spread,spring sprang sprung,stand stood stood,steal stole stolen,stick stuck stuck,sting stung stung,strike struck struck,string strung strung,strive strove striven,swear swore sworn,sweep swept swept,swim swam swum,swing swung swung,take took taken,teach taught taught,tell told told,think thought thought,throw threw thrown,understand understood understood,undertake undertook undertaken,undergo underwent undergone,wake woke woken,wear wore worn,weave wove woven,weep wept wept,win won won,withdraw withdrew withdrawn,wring wrung wrung,write wrote written";

/// Nouns that look like something else.
const NOUNS: &str = "thing king ring wing string morning evening ceiling wedding building meeting feeling beginning painting clothing housing pudding sibling viking ending warning finding understanding training testing marketing engineering bed seed speed need weed feed shed wed family city country company party body army community university history energy story policy category industry quality security society duty copy enemy economy study reply supply ally fly people children men women police feet teeth mice geese news species series means physics mathematics politics economics headquarters bus gas lens glass class boss loss address process business success access congress princess progress witness virus campus status bonus focus basis crisis analysis thesis axis tennis chaos circus census corpus animal hospital capital material signal journal festival metal rival arrival proposal approval trial goal medal criminal professional official individual potential manual music magic traffic topic fabric clinic critic logic public republic traffic relative native detective executive objective perspective alternative initiative motive table cable variable vegetable assembly monopoly anomaly supply ally family belly bully jelly butterfly july italy reply minister father mother brother sister daughter water paper number letter computer matter center centre corner winter summer december october september november dinner river power member chapter order border finger character";

/// Words on -ly that are adjectives.
const LY: &str = "friendly lovely lonely lively likely unlikely early daily weekly monthly yearly costly deadly elderly ugly silly holy orderly cowardly heavenly earthly curly chilly jolly wooly bubbly";

type Kinds = Vec<(Kind, f32)>;

struct Words {
    all: HashMap<&'static str, Kinds>,
    closed: std::collections::HashSet<&'static str>,
    open: std::collections::HashSet<&'static str>,
    only_verbs: std::collections::HashSet<&'static str>,
}

static WORDS: LazyLock<Words> = LazyLock::new(|| {
    let mut w = Words { all: HashMap::new(), closed: Default::default(), open: Default::default(), only_verbs: Default::default() };
    let kinds = |s: &str| -> Kinds {
        let mut k = Vec::new();
        for part in s.split(' ') {
            let (name, weight) = weighed(part);
            match name {
                "FW" => k.push((Kind::Nn, weight)),
                "VB" => k.extend([(Kind::Vb, weight), (Kind::Vbp, weight - 0.3)]),
                n => k.push((Kind::named(n), weight)),
            }
        }
        k
    };
    let add = |all: &mut HashMap<&'static str, Kinds>, word: &'static str, more: &[(Kind, f32)]| {
        let e = all.entry(word).or_default();
        for m in more {
            if !e.iter().any(|x| x.0 == m.0) {
                e.push(*m);
            }
        }
    };
    for l in CLOSED.lines().filter(|l| !l.is_empty()) {
        let (words, k) = l.split_once('|').expect("words | kinds");
        for word in words.split(' ') {
            w.all.insert(word, if k.contains("VB") && !k.contains("VBD") && !k.contains("VBP") { kinds(k) } else { plain(k) });
            w.closed.insert(word);
        }
    }
    for l in OPEN.lines().filter(|l| !l.is_empty()) {
        let (words, k) = l.split_once('|').expect("words | kinds");
        for word in words.split(' ') {
            add(&mut w.all, word, &kinds(k));
            w.open.insert(word);
        }
    }
    let both: std::collections::HashSet<&str> = BOTH.split(' ').collect();
    for v in IRREGULAR.split(',') {
        let f: Vec<&'static str> = v.split(' ').collect();
        let noun = if both.contains(f[0]) { -0.9 } else { -4.0 };
        if !w.all.contains_key(f[0]) {
            let mut k = vec![(Kind::Vb, -0.3), (Kind::Vbp, -0.6), (Kind::Nn, noun)];
            if f[1] == f[0] {
                k.push((Kind::Vbd, -1.0));
            }
            if f[2] == f[0] {
                k.push((Kind::Vbn, -1.2));
            }
            w.all.insert(f[0], k);
        }
        // (a form that is another word as well: left, found, ground, saw, felt)
        let other: &[(Kind, f32)] = match f[1] {
            "left" => &[(Kind::Jj, -1.2), (Kind::Nn, -2.2), (Kind::Rb, -3.0)],
            "ground" => &[(Kind::Nn, 2.0)],
            "lay" => &[(Kind::Vb, -0.7)],
            "rose" | "bit" | "shot" | "thought" | "spoke" | "wound" => &[(Kind::Nn, -0.4)],
            "bound" => &[(Kind::Jj, -1.0)],
            _ => &[],
        };
        if f[1] != f[0] {
            add(&mut w.all, f[1], &[(Kind::Vbd, if f[1] == f[2] { -0.5 } else { 0.0 })]);
        }
        if f[2] != f[0] {
            add(&mut w.all, f[2], &[(Kind::Vbn, if f[1] == f[2] { -0.8 } else { 0.0 }), (Kind::Jj, -3.2)]);
        }
        if f[1] != f[0] {
            add(&mut w.all, f[1], other);
        }
    }
    for v in VERBS.split(' ') {
        w.only_verbs.insert(v);
    }
    for v in BOTH.split(' ') {
        add(&mut w.all, v, &[(Kind::Nn, -0.35), (Kind::Vb, -1.2), (Kind::Vbp, -1.7)]);
        w.only_verbs.remove(v);
    }
    for a in ADJECTIVES.split(' ') {
        add(&mut w.all, a, &[(Kind::Jj, 0.0), (Kind::Nn, -2.8), (Kind::Rb, -4.0)]);
    }
    for v in VERBS.split(' ') {
        add(&mut w.all, v, &[(Kind::Vb, 0.0), (Kind::Vbp, -0.3), (Kind::Nn, -4.0)]);
    }
    for n in NOUNS.split(' ') {
        let k = if matches!(n, "people" | "children" | "men" | "women" | "police" | "feet" | "teeth" | "mice" | "geese" | "means" | "headquarters") { Kind::Nns } else { Kind::Nn };
        add(&mut w.all, n, &[(k, 0.0), (Kind::Jj, -3.5)]);
    }
    for n in LY.split(' ') {
        add(&mut w.all, n, &[(Kind::Jj, 0.0), (Kind::Rb, -2.0)]);
    }
    w
});

/// The kinds of a line as they stand, without the present of its verbs.
fn plain(s: &str) -> Kinds {
    s.split(' ').map(weighed).map(|(n, w)| (if n == "FW" { Kind::Nn } else { Kind::named(n) }, w)).collect()
}

pub fn is_listed(low: &str) -> bool {
    WORDS.all.contains_key(low)
}

/// A word of grammar.
pub fn is_closed(low: &str) -> bool {
    WORDS.closed.contains(low)
}

/// A word with an entry of its own in `OPEN`.
pub fn is_open(low: &str) -> bool {
    WORDS.open.contains(low)
}

/// The bare form of a verb that is no noun.
pub fn is_base_only(low: &str) -> bool {
    WORDS.only_verbs.contains(low)
}

/// The likeliest verb a form with an ending belongs to.
fn stem<'a>(low: &'a str, ending: &str, verb: impl Fn(&str) -> bool) -> Option<std::borrow::Cow<'a, str>> {
    let s = low.strip_suffix(ending).filter(|s| s.len() > 1)?;
    if verb(s) {
        return Some(s.into());
    }
    let e = format!("{s}e");
    if verb(&e) {
        return Some(e.into());
    }
    let b = s.as_bytes();
    if s.len() > 2 && s.is_ascii() && b[b.len() - 1] == b[b.len() - 2] && verb(&s[..s.len() - 1]) {
        return Some(s[..s.len() - 1].into());
    }
    s.strip_suffix('i').map(|s| format!("{s}y")).filter(|s| verb(s)).map(Into::into)
}

/// What a word can be.
pub fn may_be(low: &str, lexicon: &Lexicon) -> Kinds {
    use Kind::*;
    let words = &WORDS.all;
    if let Some(k) = words.get(low) {
        return k.clone();
    }
    let kind = |w: &str, k: Kind| words.get(w).and_then(|v| v.iter().find(|x| x.0 == k)).map(|x| x.1);
    // (what the dictionary has with both endings is a verb, at least at times)
    let conjugated = |w: &str| {
        let bare = w.strip_suffix('e').unwrap_or(w);
        lexicon.has_small(&format!("{bare}ing")) && (lexicon.has_small(&format!("{bare}ed")) || w.ends_with('y'))
    };
    let verb = |w: &str| if words.contains_key(w) { kind(w, Vb).is_some() } else { lexicon.has_small(w) && conjugated(w) };
    let ends = |all: &[&str]| all.iter().any(|e| low.len() > e.len() + 2 && low.ends_with(e));
    // a word the dictionary reads in several ways: which these are
    let readings = lexicon.readings(low);
    let reads = |t: &str| readings.iter().any(|r| r.0 == t);
    if low.ends_with("ate") && (reads("VERB") || reads("ADJ")) {
        return vec![(Vb, -0.6), (Vbp, -1.0), (Jj, -0.8), (Nn, -1.4)];
    }
    if !low.ends_with('s') && (reads("VERB") || reads("NOUN")) && low.is_ascii() && low != low.to_uppercase() {
        return if reads("VERB") { vec![(Nn, -0.4), (Vb, -1.3), (Vbp, -1.7), (Jj, -2.7)] } else { vec![(Vb, -0.5), (Vbp, -0.9), (Nn, -1.0), (Jj, -3.2)] };
    }
    if low.contains('-') {
        // a compound: by its last part
        let last = low.rsplit('-').next().unwrap_or(low);
        let mut k = if last.len() > 1 { may_be(last, lexicon) } else { vec![(Nn, 0.0)] };
        k.retain(|x| !matches!(x.0, Vb | Vbp | Vbz | Vbd | In | Rp | To | Ins | Md | Dt));
        k.push((Jj, -0.4));
        if k.iter().all(|x| x.0 != Nn) {
            k.push((Nn, -1.2));
        }
        return k;
    }
    if let Some(bare) = low.strip_suffix("in'").or_else(|| low.strip_suffix("in")).filter(|b| b.len() > 2) {
        if low.ends_with('\'') || (!lexicon.has_small(low) && verb(bare)) {
            return vec![(Vbg, 0.0), (Nn, -2.0)];
        }
    }
    if ends(&["ing"]) {
        let noun = if lexicon.has_small(&format!("{low}s")) { -1.3 } else { -2.2 };
        return vec![(Vbg, 0.0), (Nn, noun), (Jj, -2.7)];
    }
    if ends(&["ed"]) && !low.ends_with("eed") {
        return match stem(low, "ed", verb) {
            Some(_) => vec![(Vbn, -0.6), (Vbd, -0.7), (Jj, -2.2)],
            None => vec![(Jj, -0.7), (Vbn, -0.9), (Vbd, -1.2), (Nn, -3.0)],
        };
    }
    if ends(&["ly"]) {
        return vec![(Rb, 0.0), (Jj, -3.0), (Nn, -5.0)];
    }
    if ends(&["est"]) && stem(low, "est", |w| kind(w, Jj).is_some() || lexicon.has_small(&format!("{w}ly"))).is_some() {
        return vec![(Jjs, 0.0), (Rbs, -2.5), (Nn, -3.0)];
    }
    if ends(&["er"]) && stem(low, "er", |w| kind(w, Jj).is_some_and(|x| x > -1.0)).is_some() {
        return vec![(Jjr, 0.0), (Rbr, -1.2), (Nn, -2.0)];
    }
    if low.ends_with('s') && !ends(&["ss", "us", "is", "ous"]) && low.len() > 2 && !low.ends_with("'s") {
        let one = &low[..low.len() - 1];
        let es = low.strip_suffix("es").filter(|s| s.ends_with(['s', 'x', 'z', 'h', 'o']));
        let ies = low.strip_suffix("ies").map(|s| format!("{s}y"));
        let base = [Some(one), es, ies.as_deref()].into_iter().flatten().find(|w| words.contains_key(w) || lexicon.has_small(w));
        let Some(base) = base else { return vec![(Nns, 0.0), (Vbz, -4.0), (Nn, -3.0)] };
        let (n, v) = (kind(base, Nn), kind(base, Vb));
        return match (n, v) {
            // (in the third person it is a verb less often than the bare form is, which has the whole present and more)
            (Some(n), Some(v)) => vec![(Nns, n.min(0.0)), (Vbz, v - 0.3)],
            (None, Some(_)) => vec![(Vbz, 0.0), (Nns, -4.0)],
            _ if words.contains_key(base) => vec![(Nns, 0.0), (Vbz, -4.5)],
            _ if verb(base) => vec![(Nns, -0.2), (Vbz, -2.0)],
            _ => vec![(Nns, 0.0), (Vbz, -4.0)],
        };
    }
    if ends(&["men"]) {
        return vec![(Nns, 0.0), (Nn, -2.0)];
    }
    if ends(&["tion", "sion", "ment", "ness", "ity", "ism", "ist", "ship", "hood", "ance", "ence", "ology", "dom", "eer", "tor", "sor", "ure"]) {
        return vec![(Nn, 0.0), (Jj, -4.5), (Vb, if verb(low) { -2.5 } else { -6.0 }), (Vbp, if verb(low) { -3.0 } else { -6.5 })];
    }
    if ends(&["ous", "ful", "ive", "able", "ible", "ical", "less", "ish", "al", "ic", "ary", "ian", "ese", "ant", "ent"]) {
        return vec![(Jj, 0.0), (Nn, -1.2), (Vb, if verb(low) { -2.5 } else { -6.0 })];
    }
    if ends(&["ize", "ise", "ify"]) && verb(low) {
        return vec![(Vb, 0.0), (Vbp, -0.3), (Nn, -2.5)];
    }
    if ends(&["ate"]) && verb(low) {
        return vec![(Vb, 0.0), (Vbp, -0.4), (Jj, -1.6), (Nn, -1.6)];
    }
    let mut k = vec![(Nn, 0.0), (Jj, if lexicon.has_small(&format!("{low}ly")) || lexicon.has_small(&format!("{low}ness")) { -0.8 } else { -2.7 })];
    if verb(low) {
        k.extend([(Vb, -1.7), (Vbp, -2.2)]);
    } else {
        k.extend([(Vb, -5.0), (Vbp, -5.0)]);
    }
    k
}

/// 's: of whom, or "is", "has"; behind "let" it is "us".
pub fn apostrophe_s(s: &Sentence, i: usize) -> Kinds {
    use Kind::*;
    let before = if i > 0 { s.low[i - 1].as_str() } else { "" };
    match before {
        "let" => vec![(Pro, 0.0)],
        "it" | "he" | "she" | "that" | "there" | "here" | "what" | "who" | "where" | "how" | "when" | "this" => vec![(Bez, 0.0), (Hvz, -2.5), (Pos, -4.0)],
        _ => vec![(Pos, 0.0), (Bez, -2.2), (Hvz, -4.0)],
    }
}

/// Verbs that a sentence follows, with or without a "that".
const SAYING: &str = "say says said saying think thinks thought know knows knew known believe believes believed argue argues argued claim claims claimed report reports reported hope hopes hoped feel feels felt find finds found show shows showed shown prove proves proved suggest suggests suggested mean means meant allege alleges alleged agree agrees agreed assume assumed ensure ensures note notes noted notice noticed learn learned tell tells told realize realized realise realised understand understood see saw seen hear heard fear feared doubt doubts deny denied denies explain explained explains announce announced announces admit admitted admits insist insisted insists state stated states indicate indicates indicated imply implies implied conclude concluded reveal revealed reveals discover discovered demonstrate demonstrated confirm confirmed confirms warn warned warns promise promised require requires required demand demanded recommend recommended wish wished guess bet sure glad afraid aware certain clear true likely possible important sorry convinced fact idea so is was seems seemed appears appeared provided given evidence belief view rumor rumour news sign proof extent degree notion theory impression feeling fear";

fn is_one_of(list: &str, w: &str) -> bool {
    !w.is_empty() && list.split(' ').any(|x| x == w)
}

/// "that": what follows tells whether it points at something ("that house", "that is") or opens a clause.
pub fn that(s: &Sentence, i: usize, all: &mut Kinds) {
    use Kind::*;
    let at = |j: usize| s.low.get(j).map_or("", String::as_str);
    let before = if i > 0 { at(i - 1) } else { "" };
    let next = at(i + 1);
    let raw = s.words.get(i + 1).copied().unwrap_or("");
    let has = |w: &str, k: Kind| WORDS.all.get(w).is_some_and(|v| v.iter().any(|x| x.0 == k && x.1 > -1.6));
    let pronoun = has(next, Prs) || matches!(next, "the" | "a" | "an" | "this" | "these" | "those" | "my" | "your" | "his" | "her" | "their" | "our" | "its" | "there" | "if" | "when" | "some" | "any" | "no" | "every" | "all" | "each" | "one" | "someone" | "everyone" | "nobody" | "both");
    let plural = !next.ends_with("ss") && next.ends_with('s') && next.len() > 3 && !has(next, Vbz) && !has(next, Bez) && !matches!(next, "was" | "has" | "does");
    let name = raw.starts_with(char::is_uppercase) && raw != "I";
    let saying = is_one_of(SAYING, before);
    let mut more = |k: Kind, w: f32| all.iter_mut().filter(|c| c.0 == k).for_each(|c| c.1 += w);
    if pronoun || plural || name || next == "\"" || next == "“" {
        more(Ins, if saying { 3.0 } else { 1.8 });
    } else if saying {
        more(Ins, 1.0);
        more(Dt, -0.5);
    }
    if matches!(next, "" | "." | "," | "?" | "!" | ";" | ":" | ")" | "\"" | "”" | "..." | "-" | "--" | "–" | "—") {
        // (alone: "do that." But not "said that, if it rains ..")
        more(Dp, if saying && next == "," { 1.0 } else { 4.0 });
    }
    let verb = matches!(next, "'s" | "’s" | "is" | "was" | "would" | "will" | "'d" | "'ll" | "can" | "could" | "might" | "may" | "should" | "has" | "had" | "does" | "did" | "makes" | "means" | "seems" | "sounds" | "looks");
    if verb && matches!(before, "" | "," | "." | "?" | "!" | ";" | ":" | "and" | "but" | "so" | "or" | "\"" | "“" | "-" | "—" | "yes" | "no" | "if" | "when" | "because" | "think" | "guess" | "know" | "believe" | "say" | "sure" | "well" | "oh" | "though" | "since" | "as" | "how" | "what" | "why" | "where") {
        more(Dp, 2.5);
        more(Wdt, -2.0);
    }
    if WORDS.all.get(next).is_some_and(|v| v.iter().any(|x| matches!(x.0, Vbp | Vbz | Vbd | Md) && x.1 > -1.5)) && before.ends_with('s') && !saying {
        more(Wdt, 1.5);
    }
    if is_one_of("of in at on by for with from about like than to into over after before under during through and but or as", before) {
        more(Dt, 1.0);
        more(Dp, 0.8);
        more(Wdt, -1.0);
    }
}

/// What the words next to one say about it, beyond their kinds.
pub fn hint(s: &Sentence, i: usize, all: &mut Kinds) {
    use Kind::*;
    let at = |j: usize| s.low.get(j).map_or("", String::as_str);
    let (before, next) = (if i > 0 { at(i - 1) } else { "" }, at(i + 1));
    let mut more = |kinds: &[Kind], w: f32| all.iter_mut().filter(|c| kinds.contains(&c.0)).for_each(|c| c.1 += w);
    let verb = [Vb, Vbp, Vbz, Vbd];
    let noun = |w: &str| WORDS.all.get(w).map_or(w.len() > 2 && w.chars().all(char::is_alphabetic), |v| v.iter().any(|x| matches!(x.0, Nn | Nns | Jj) && x.1 > -1.0));
    match at(i) {
        // (the letter)
        "a" => {
            let named = is_one_of("plan vitamin type grade class group level hepatitis section exhibit team option point side row appendix part figure letter an schedule chapter unit block wing", before);
            if next.is_empty() || !next.starts_with(char::is_alphanumeric) && !matches!(next, "\"" | "“" | "'" | "‘" | "$" | "£" | "€" | "(" | "[" | "`" | "``" | "." ) || (s.words[i] == "A" && named) || (next == "." && i > 0) {
                more(&[Nn], 9.0);
            }
        }
        // (what it belongs to: a verb behind it, or a place)
        "to" => {
            const TO_DO: &str = "order way ways able unable want wants wanted wanting need needs needed fail fails failed failing try tries tried trying going gon used have has had having ought begin begins began decide decides decided deciding refuse refuses refused refusing continue continues continued continuing allow allows allowed allowing like likes liked hope hopes hoped plan plans planned planning agree agreed agrees manage manages managed ability inability opportunity opportunities chance attempt attempts attempted effort efforts right time ready likely unlikely seem seems seemed appear appears appeared supposed required require requires forced force forces designed how what where when whether not easy hard difficult possible impossible necessary important willing eager happy sure expected expect expects tend tends tended choose chose chosen prefer promise promised threatened decision desire wish wished wishes intend intends intended meant enough encourage encourages encouraged enable enables enabled help helps helped ask asks asked told tell tells reason permission set free love loves loved hate start starts started stop stopped learn learned proceed proceeded came managed permitted advised persuaded invited urged ordered tempted";
            const TO_IT: &str = "due according thanks access addition response relation prior contrary lead leads led contribute contributes contributed contributing compared related similar next close closer back return returns returned moved moves attached added adds listen listened listening talk talked talking speak spoke refer refers referred referring object belongs belong belonged adjacent equal attributed limited respect regard subject exposure reply replied open married transferred applied apply applies attention according superior inferior equivalent parallel opposed pursuant introduction solution key answer damage dedicated devoted";
            if is_one_of(TO_DO, before) {
                more(&[To], 1.5);
            } else if is_one_of(TO_IT, before) {
                more(&[In], 1.5);
            }
        }
        "close" | "closer" => {
            if next == "to" && before != "to" {
                more(&[Jj, Rb, Jjr, Rbr], 3.0);
            } else if is_one_of("up range friend friends friendship family ties tie relationship relationships proximity attention look call enough quarters contact second third by together behind knit combat", next) {
                more(&[Jj, Rb], 2.0);
            } else if before == "the" && (is_one_of("of . , ; and at on", next) || next.is_empty()) {
                more(&[Nn], 4.0);
            }
        }
        "content" => {
            let made = i > 1 && is_one_of("make made makes making keep keeps kept feel feels felt", at(i - 2));
            if made || matches!(next, "with" | "to") || is_one_of("is was were are be been seem seems seemed very quite perfectly not", before) {
                more(&[Jj], 2.5);
            }
        }
        "live" => {
            if is_one_of("music show shows performance performances album albums recording recordings band bands tour audience audiences action broadcast broadcasts television tv concert concerts version versions video videos dvd coverage stream streaming act acts events event entertainment birth births animals animal set sets sound feed chat bait ammunition wire report reports cd debut session sessions studio sports game games theatre theater stage footage", next) {
                more(&[Jj], 3.0);
            } else if is_one_of("in at on with together near among there here longer under alone and without within by off up for through", next) && !is_one_of("is are was were be been a the performed recorded broadcast perform played play playing performing recording went go goes aired shown", before) {
                more(&verb, 1.5);
            }
        }
        "lives" => {
            if is_one_of("in with on near at there here alone up between together as by for under", next) && !is_one_of("their our your his her its my the lost many of these those other", before) || matches!(before, "who" | "he" | "she" | "it") {
                more(&[Vbz], 1.8);
            } else if next == "and" && at(i + 2) == "works" {
                more(&[Vbz], 3.0);
            }
        }
        // (tiny)
        "minute" => {
            let counted = before == "-" || is_one_of("one two three four five six seven eight nine ten fifteen twenty thirty forty sixty ninety per every each last final first next another half this that any", before) || before.ends_with(|c: char| c.is_ascii_digit());
            let time = is_one_of("walk walks drive ride hand hands book mark break silence later ago or and by long steak man games game maid video videos film speech read run delay", next);
            if noun(next) && !counted && !time && !matches!(next, "" | "." | "," | "of") {
                more(&[Jj], 4.5);
            }
        }
        "refuse" if is_one_of("collection disposal management bin bins areas site sites dump dumps pit pits heap heaps bags collector collectors truck trucks incinerator services pile piles", next) => more(&[Nn], 5.0),
        "wound" => {
            let round = is_one_of("around round onto through down together back", next) && !is_one_of("the a his her its this that entry exit", before);
            if next == "up" || round || before.ends_with("ly") || (before == "-" && i > 1 && at(i - 2).ends_with("ly")) {
                more(&[Vbd, Vbn], 6.0);
            }
        }
        _ => {}
    }
    // "Turner and Hudson estimate": two of them, so the verb has no -s
    let joined = i > 2 && (1..=3).any(|k| i > k + 1 && matches!(at(i - 1 - k), "and" | "&") && s.words[i - 2 - k].starts_with(char::is_uppercase)) && s.words[i - 1].starts_with(char::is_uppercase);
    if joined && !s.words[i].starts_with(char::is_uppercase) {
        more(&[Vbp], 2.0);
    }
    // "to reduce costs and increase income": as the one before the "and", if something follows that it is done to
    if matches!(before, "and" | "or" | "," | "&") && !matches!(next, "of" | "," | "." | "is" | "was" | "in" | "and" | "") {
        let from = (0..i).rev().take_while(|&j| !matches!(s.words[j], "." | ";" | ":" | "?" | "!")).take(16).last().unwrap_or(i);
        let bare = |j: usize| WORDS.all.get(at(j)).is_some_and(|v| v.iter().any(|x| x.0 == Vb && x.1 > -1.6)) || at(j).ends_with("ize");
        if (from..i.saturating_sub(2)).any(|j| matches!(at(j), "to" | "can" | "could" | "will" | "would" | "should" | "may" | "might" | "must" | "that" | "which") && bare(j + 1)) {
            more(&[Vb, Vbp], 1.6);
        }
    }
}

/// "in" that belongs to a verb and has nothing behind it: "came in to look", "log in with".
pub fn goes_in(s: &Sentence, i: usize) -> bool {
    const GOES: &str = "come comes came coming go goes went going gone check checks checked checking type types typed typing log logs logged logging sign signs signed signing move moves moved moving drop drops dropped jump jumps jumped bring brings brought bringing let lets letting fill fills filled filling call calls called calling step steps stepped walk walks walked walking send sends sent sending take takes took taken turn turned turning put puts putting dig digging dug break broke settle settled join joined kick kicked hand handed plug plugged fit fits stay stayed get gets got getting cut cuts chime tune tuned lean leaned sink sank pull pulled push pushed climb climbed rush rushed burst poured fly flew drive drove moved barged tucked locked buckle dial dialed zoom opt chip pitch cave caved trade ride phase phased blend blended keep kept invited invite";
    let next = s.low.get(i + 1).map_or("", String::as_str);
    let object = i > 1 && matches!(s.low[i - 1].as_str(), "me" | "him" | "her" | "us" | "them" | "it" | "you" | "people");
    let verb = if i == 0 { "" } else if object { &s.low[i - 2] } else { &s.low[i - 1] };
    is_one_of(GOES, verb) && is_one_of("to and or on at for from with until till early late here there anywhere again now today tomorrow yesterday tonight before after when while because if as so but , . ! ?", next)
}

/// Words around one in its sentence, near enough to tell what it is about.
fn around<'a>(words: &'a [&'a str], i: usize) -> impl Iterator<Item = String> + 'a {
    let ends = |w: &&str| matches!(*w, "." | "!" | "?" | ";");
    let from = words[..i].iter().rposition(ends).map_or(0, |j| j + 1).max(i.saturating_sub(9));
    let to = words[i..].iter().position(ends).map_or(words.len(), |j| i + j).min(i + 10);
    (from..to.max(from)).filter(move |&j| j != i).map(|j| words[j].to_lowercase())
}

/// Where the tag of a word needs more than its neighbours, or is another one for misaki's dictionary.
pub fn settle(words: &[&str], kinds: &[Kind], i: usize) -> Option<&'static str> {
    use Kind::*;
    let low = words[i].to_lowercase();
    let k = kinds[i];
    match low.as_str() {
        // (misaki reads VBP "read" as the past, which is what spaCy mostly means by it)
        "read" | "reread" if matches!(k, Vbp | Vbd | Vbn | Vb) => {
            let next = words.get(i + 1).map_or(String::new(), |w| w.to_lowercase());
            let plain = matches!(next.as_str(), "-" | "only" | "write" | "receipt" | "receipts" | "access" | "speed" | "speeds" | "/") || (next == "or" && words.get(i + 2).is_some_and(|w| w.eq_ignore_ascii_case("write")));
            if plain {
                return Some("VB");
            }
            match k {
                Vbn => None,
                Vb if governed(words, kinds, i) => None,
                _ => Some(if is_past(words, kinds, i) { "VBD" } else { "VB" }),
            }
        }
        "wound" if k == Vbp => Some("VB"),
        // One word for two things: the dictionary keeps the second one under another kind.
        // (music under the adjective, the fish under the rest)
        "bass" => {
            const FISH: &str = "fish fishing fisherman fishermen lake lakes sea largemouth smallmouth striped trout caught catch pike perch bait lure lures river rivers angler anglers species salmon carp pond freshwater mouth bream crappie walleye boat eat grilled chilean fillet spotted rock-bass";
            let fish = around(words, i).filter(|w| is_one_of(FISH, w)).count();
            Some(if fish > 0 { "NN" } else { "JJ" })
        }
        // (the front of a ship and the bending under the verb, knot and weapon under the rest)
        "bow" | "bows" if matches!(k, Nn | Nns | Nnp | Jj) => {
            const SHIP: &str = "ship ships ship's hull stern port starboard vessel vessel's boat boats deck wave waves thruster thrusters section torpedo sank sinking water waterline anchor knots bridge cable shot across sailed aft midships keel visor submarine gun guns doors tubes tube ballast raked bulbous river audience deep slight low final took takes taking take head gave wow knee kneeling curtsy respectful polite stage";
            const KNOT: &str = "arrow arrows tie ties ribbon ribbons hair violin cello strings string archer archers archery quiver hunting longbow crossbow weapon weapons shoot shooting drawn compound recurve pink red gift neck fiddle played sword swords spear spears hunter wooden bells legged street church";
            let n = |list: &str| around(words, i).filter(|w| is_one_of(list, w)).count();
            let taken = i > 1 && is_one_of("take took takes taken taking give gave final", &words[i - 2].to_lowercase());
            (taken || n(SHIP) > n(KNOT)).then_some("VB")
        }
        // (a rip under the verb, those of eyes under the rest)
        "tear" | "tears" if matches!(k, Nn | Nns | Nnp | Jj) => {
            const RIP: &str = "wear ligament muscle meniscus cuff rotator acl labrum fabric tendon knee shoulder hamstring achilles calf groin partial cartilage retinal aortic resistant paper page pages sheet strength surgery injury injured apart off down hole holes repair cloth sail skin plastic suffered muscles ligaments";
            const EYE: &str = "eye eyes cry crying cried gas wept weeping sad sadness laughter joy shed face cheek cheeks film gland glands fear rolled wiped duct ducts burst drop drops blood sweat smile emotion emotional grief";
            let n = |list: &str| around(words, i).filter(|w| is_one_of(list, w)).count();
            (n(RIP) > n(EYE)).then_some("VB")
        }
        // (tools under the verb, those of a graph under the rest)
        "axes" => {
            const GRAPH: &str = "x y z x- y- axis coordinate coordinates rotation rotate rotated rotational symmetry plane planes graph chart plot orthogonal perpendicular parallel horizontal vertical principal major minor two three four angle angles crystal optical ellipse ellipsoid dimension dimensions dimensional cartesian along spatial motion center centre degrees freedom variables scale scales labeled system vector vectors aligned inertia street streets rotating optic polarization direction directions stability analysis longitudinal lateral frame spin space circle line lines geometry";
            const TOOL: &str = "stone bronze iron tools tool battle hand swords sword knives knife hoes hammers hammer chisels crossed neolithic flint wood woodcutters weapons weapon spears spear head heads copper polished ice throwing chopping handle handles shields bows arrows arrowheads pottery hatchets blades blade picks pick celts daggers armed steel pottery fascism lictor flakes adzes saws shovels steel";
            let n = |list: &str| around(words, i).filter(|w| is_one_of(list, w)).count();
            (n(TOOL) > n(GRAPH)).then_some("VBZ")
        }
        _ => None,
    }
}

/// Another word that a word is said as: two that are written alike, of which the dictionary has one.
pub fn said_as(words: &[&str], tags: &[&str], i: usize) -> Option<&'static str> {
    let low = words[i].to_lowercase();
    let noun = tags[i].starts_with("NN") || tags[i].starts_with("JJ");
    let next = words.get(i + 1).map_or(String::new(), |w| w.to_lowercase());
    let before = if i > 0 { words[i - 1].to_lowercase() } else { String::new() };
    match low.as_str() {
        // (the metal)
        "lead" | "leads" if words[i] != "LEAD" => {
            const OF_LEAD: &str = "pipe pipes piping paint paints poisoning acetate acid acids oxide oxides sulfide sulphide sulfate carbonate chloride nitrate iodide azide chromate battery batteries shot bullet bullets ball balls ore ores mine mines mining miner miners glass glaze glazes shielding crystal weights solder contamination concentration concentrations ingot ingots coffin coffins roof roofs roofing toy smelter smelting smelters pencil pencils plate plates sheet sheeting seal seals exposure isotope isotopes compound compounds alloy alloys deposits dioxide tetraoxide additive additives levels pollution tetroxide zirconate dust slag foil lined";
            const METALS: &str = "zinc copper tin silver mercury cadmium arsenic metal metals ore ores smelting smelted smelter poisoning toxic molten antimony nickel iron uranium bismuth thallium chromium barium lead's isotopes mined mines galena alloy gasoline petrol fluorine tungsten gold sulfur paint coal";
            let metal = is_one_of(OF_LEAD, &next) || (next == "-" && words.get(i + 2).is_some_and(|w| is_one_of("free based acid lined bearing glazed silver zinc tin lead contaminated coated", &w.to_lowercase())));
            let near = || !matches!(before.as_str(), "the" | "a" | "his" | "her" | "their" | "its" | "to" | "into" | "early" | "no" | "will" | "would" | "can" | "could" | "may" | "might" | "that" | "which") && around(words, i).filter(|w| is_one_of(METALS, w)).count() > 0;
            // ("of lead", "lead is a metal": what one leads has an article)
            let stuff = noun && is_one_of("of containing contain contains with both in from . ; :", if before.is_empty() { "." } else { &before }) && is_one_of(". , ; ) is was are has have and or can tends melts pellets constructed used", if next.is_empty() { "." } else { &next });
            (low == "lead" && (stuff || (metal && !matches!(before.as_str(), "to" | "will" | "would" | "can" | "could" | "may")) || (noun && near()))).then_some("led")
        }
        // (what one sends with an application)
        "resume" | "resumes" if noun && (is_one_of("a my your his her their our the updated professional impressive strong good new resume's cv", &before) || matches!(next.as_str(), "." | "," | "builder" | "template" | "writing")) => Some(if low == "resume" { "résumé" } else { "résumés" }),
        _ => None,
    }
}

/// Whether the bare form of a verb is what stands there: behind "to", "can", "did" .., also "to write and read".
fn governed(words: &[&str], kinds: &[Kind], i: usize) -> bool {
    use Kind::*;
    let mut j = i;
    while j > 0 {
        j -= 1;
        match kinds[j] {
            Rb | Rbr | Rbs | Prs | Pro => {}
            To | Md | Do | Dop | Doz | Dod => return true,
            Cc | Comma | Sym => {
                // what the "and" joins: the verb before it
                let verb = (0..j).rev().find(|&v| matches!(kinds[v], Vb | Vbd | Vbn | Vbz | Vbp | Vbg | Bed | Bez | Bep | Hvd | Hvz | Hvp | Md));
                return verb.is_none_or(|v| matches!(kinds[v], Vb | Vbz | Vbp | Vbg | Md | Bez | Bep | Hvz | Hvp));
            }
            _ => break,
        }
    }
    // (an order: "Read the manual"; "let him read", "help them read")
    j == 0 || kinds[..i].iter().all(|k| matches!(k, Uh | Comma | Open | Lrb | Colon | Cd | Space)) || words[..i].iter().rev().take(3).any(|w| matches!(w.to_lowercase().as_str(), "let" | "help" | "make" | "made" | "helped" | "watch" | "hear" | "heard"))
}

/// Whether a "read" that could be both is the past.
fn is_past(words: &[&str], kinds: &[Kind], i: usize) -> bool {
    use Kind::*;
    let before = words[..i].iter().rev().zip(kinds[..i].iter().rev()).take_while(|(_, k)| **k != Stop).find(|(_, k)| matches!(k, Prs | Pro | Nn | Nns | Nnp | Nnps | Wp | Wdt | Dp));
    // "he read", "the man read": the present would have an -s
    if let Some((w, k)) = before {
        if matches!(w.to_lowercase().as_str(), "he" | "she" | "it") || matches!(k, Nn | Nnp) {
            return true;
        }
    }
    // the other verbs of the sentence
    let (mut past, mut now) = (0, 0);
    let from = kinds[..i].iter().rposition(|k| *k == Stop).map_or(0, |j| j + 1);
    let to = kinds[i..].iter().position(|k| *k == Stop).map_or(kinds.len(), |j| i + j);
    for (j, (w, k)) in words.iter().zip(kinds).enumerate().filter(|(j, (w, _))| *j != i && (from..to).contains(j) && !w.eq_ignore_ascii_case(words[i])) {
        let near = if j.abs_diff(i) < 12 { 2 } else { 1 };
        match k {
            Vbd | Bed | Hvd | Dod => past += near,
            Vbz | Vbp | Bez | Bep | Hvz | Hvp | Doz | Dop | Md => now += near,
            _ => {}
        }
        // (when: said of this part of the sentence)
        if kinds[i.min(j)..i.max(j)].contains(&Comma) {
            continue;
        }
        match w.to_lowercase().as_str() {
            "yesterday" | "ago" | "once" | "recently" => past += 3,
            "often" | "usually" | "always" | "every" | "everyday" | "sometimes" | "never" => now += 1,
            _ => {}
        }
    }
    past > now
}
