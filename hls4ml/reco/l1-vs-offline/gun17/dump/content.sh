G=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17
for s in A B; do edmDumpEventContent $G/${s}_step2.root > content_$s.txt 2>&1; done
