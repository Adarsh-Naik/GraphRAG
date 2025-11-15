# GraphRAG

### Setup neo4j using docker, run following command

docker run \
    --name my-neo4j-container \
    -p 7474:7474 -p 7687:7687 \
    -d \
    -e NEO4J_AUTH=neo4j/neo4j@123 \
    -e NEO4J_PLUGINS='["apoc"]' \
    neo4j:latest

### Access neo4j UI on 

http://localhost:7474/browser/preview/
