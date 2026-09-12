# Normalised covert-network topology

`edges.csv` is the deterministic P1 normalisation of seven source networks from the UCINET
covert-network collection. It uses the frozen schema:

`network, layer, src, dst, weight, phase`

Raw archives are intentionally not committed. Their source pages, archive checksums, access state
and licence caveat are recorded in `manifests/datasets.yaml`. Node labels are namespaced by source
network to prevent accidental cross-dataset identity merges.

The build retains all 11 CAVIAR phases. Ndrangheta's person-by-meeting matrix is projected into
person-person co-attendance edges with the meeting column retained as `phase`. Attribute CSVs are
not ingested because protected attributes are excluded from Sutra's scoring path.
