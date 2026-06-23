# checking if the database has been populated
from ingestion_pipeline import vector_store 

db_data = vector_store.get()
total_chunks = len(db_data['ids']) #  counting how many items are inside of the 'ids'array
print(f"The vector database contains {total_chunks} embedded chunks")

# to check if the data isnt corrupted or anything during storing , inspecting a sampel document
if total_chunks > 0 :
    print(f"\n--sample document--")
    print(f"    First chunk id : {db_data['ids'][0]}")
    print(f"First Chunk Content : {db_data['documents'][0][:150]}")# Shows first 150 chars
else :
    raise Exception("the database is empty")