-- Campus Policy Helpdesk: Supabase schema
--
-- Run this once in the Supabase SQL editor (Dashboard -> SQL -> New query).
-- It creates the chunk table, a per-tenant similarity-search function, and
-- locks the table down to the service-role key used by the Streamlit server.

create extension if not exists vector;

create table if not exists public.chunks (
    id         text primary key,          -- "<owner>::<chunk_id>"
    owner      text not null,             -- tenant key (signed-in email)
    doc_name   text not null,
    page       text not null,
    content    text not null,
    embedding  vector(512) not null,      -- must match rag/embeddings.DEFAULT_DIM
    created_at timestamptz not null default now()
);

create index if not exists chunks_owner_idx
    on public.chunks (owner);

create index if not exists chunks_owner_doc_idx
    on public.chunks (owner, doc_name);

create index if not exists chunks_embedding_idx
    on public.chunks using hnsw (embedding vector_cosine_ops);

-- The store filters by owner on every read and write. RLS plus a revoke keeps
-- the table unreachable from the browser (anon/authenticated keys); only the
-- server-side service-role key can touch it.
alter table public.chunks enable row level security;
revoke all on public.chunks from anon, authenticated;

-- Similarity search restricted to one tenant.
create or replace function public.match_chunks(
    query_embedding vector(512),
    match_owner     text,
    match_count     int default 8
)
returns table (
    id         text,
    doc_name   text,
    page       text,
    content    text,
    similarity double precision
)
language sql
stable
as $$
    select
        c.id,
        c.doc_name,
        c.page,
        c.content,
        1 - (c.embedding <=> query_embedding) as similarity
    from public.chunks c
    where c.owner = match_owner
    order by c.embedding <=> query_embedding
    limit greatest(1, least(match_count, 50));
$$;

revoke all on function public.match_chunks(vector, text, int) from anon, authenticated;
