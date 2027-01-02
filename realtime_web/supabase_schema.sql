-- Mova / CTMF Supabase schema and account seed
-- Run this file once in Supabase Dashboard > SQL Editor.

create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  name text not null,
  email text not null,
  phone text,
  role text not null default 'user' check (role in ('admin', 'user')),
  avatar_url text,
  status text not null default 'active',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.user_settings (
  user_id uuid primary key references public.profiles(id) on delete cascade,
  preferred_language text not null default 'vi',
  notifications_enabled boolean not null default true,
  reduced_motion boolean not null default false,
  privacy_consent boolean not null default false,
  updated_at timestamptz not null default now()
);

create table if not exists public.devices (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references public.profiles(id) on delete cascade,
  name text not null,
  device_type text not null check (device_type in ('rgb_camera', 'skeleton', 'imu_watch', 'other')),
  device_id text,
  status text not null default 'offline',
  last_seen_at timestamptz,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.device_connections (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references public.profiles(id) on delete cascade,
  device_id uuid not null references public.devices(id) on delete cascade,
  status text not null default 'disconnected',
  connected_at timestamptz,
  disconnected_at timestamptz,
  signal_quality text,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.activity_sessions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references public.profiles(id) on delete cascade,
  name text not null,
  status text not null default 'live' check (status in ('live', 'completed', 'cancelled')),
  started_at timestamptz not null default now(),
  ended_at timestamptz,
  duration_sec integer,
  consent_given boolean not null default false,
  source text not null default 'realtime_web',
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.session_segments (
  id uuid primary key default gen_random_uuid(),
  session_id uuid not null references public.activity_sessions(id) on delete cascade,
  action_name text not null,
  start_sec numeric not null,
  end_sec numeric not null,
  confidence numeric check (confidence >= 0 and confidence <= 1),
  model_name text,
  created_at timestamptz not null default now()
);

create table if not exists public.audit_logs (
  id uuid primary key default gen_random_uuid(),
  actor_id uuid references public.profiles(id) on delete set null,
  action text not null,
  resource_type text,
  resource_id text,
  result text not null default 'success',
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists set_profiles_updated_at on public.profiles;
create trigger set_profiles_updated_at before update on public.profiles
for each row execute function public.set_updated_at();

drop trigger if exists set_user_settings_updated_at on public.user_settings;
create trigger set_user_settings_updated_at before update on public.user_settings
for each row execute function public.set_updated_at();

drop trigger if exists set_devices_updated_at on public.devices;
create trigger set_devices_updated_at before update on public.devices
for each row execute function public.set_updated_at();

drop trigger if exists set_activity_sessions_updated_at on public.activity_sessions;
create trigger set_activity_sessions_updated_at before update on public.activity_sessions
for each row execute function public.set_updated_at();

insert into public.profiles (id, name, email, phone, role, status)
values
  ('13910cda-a72f-45d7-b751-e98f0cb1ee78', 'Quang Vinh', 'mova.ctmf@gmail.com', '0987742281', 'admin', 'active'),
  ('08eab8fc-c546-4732-8bcd-f94e4b51b4d4', 'Nguyễn Quang Vinh', 'vinhshindo210720@gmail.com', '0987742281', 'user', 'active')
on conflict (id) do update
set name = excluded.name,
    email = excluded.email,
    phone = excluded.phone,
    role = excluded.role,
    status = excluded.status,
    updated_at = now();

insert into public.user_settings (user_id)
values
  ('13910cda-a72f-45d7-b751-e98f0cb1ee78'),
  ('08eab8fc-c546-4732-8bcd-f94e4b51b4d4')
on conflict (user_id) do nothing;

create or replace function public.handle_new_auth_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.profiles (id, name, email, phone, role)
  values (
    new.id,
    coalesce(new.raw_user_meta_data ->> 'name', split_part(new.email, '@', 1)),
    coalesce(new.email, ''),
    new.raw_user_meta_data ->> 'phone',
    coalesce(nullif(new.raw_user_meta_data ->> 'role', ''), 'user')
  )
  on conflict (id) do update
  set name = excluded.name,
      email = excluded.email,
      phone = excluded.phone,
      role = excluded.role,
      updated_at = now();

  insert into public.user_settings (user_id)
  values (new.id)
  on conflict (user_id) do nothing;

  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
after insert on auth.users
for each row execute function public.handle_new_auth_user();

alter table public.profiles enable row level security;
alter table public.user_settings enable row level security;
alter table public.devices enable row level security;
alter table public.device_connections enable row level security;
alter table public.activity_sessions enable row level security;
alter table public.session_segments enable row level security;
alter table public.audit_logs enable row level security;

create or replace function public.is_admin()
returns boolean
language sql
stable
security definer
set search_path = public
as $$
  select exists (
    select 1
    from public.profiles
    where id = auth.uid() and role = 'admin'
  );
$$;

drop policy if exists "profiles_own_or_admin_select" on public.profiles;
create policy "profiles_own_or_admin_select" on public.profiles
for select using (id = auth.uid() or public.is_admin());

drop policy if exists "profiles_own_update" on public.profiles;
create policy "profiles_own_update" on public.profiles
for update using (id = auth.uid()) with check (id = auth.uid());

drop policy if exists "settings_own" on public.user_settings;
create policy "settings_own" on public.user_settings
for all using (user_id = auth.uid()) with check (user_id = auth.uid());

drop policy if exists "devices_own_or_admin" on public.devices;
create policy "devices_own_or_admin" on public.devices
for all using (owner_id = auth.uid() or public.is_admin())
with check (owner_id = auth.uid() or public.is_admin());

drop policy if exists "connections_own_or_admin" on public.device_connections;
create policy "connections_own_or_admin" on public.device_connections
for all using (owner_id = auth.uid() or public.is_admin())
with check (owner_id = auth.uid() or public.is_admin());

drop policy if exists "sessions_own_or_admin" on public.activity_sessions;
create policy "sessions_own_or_admin" on public.activity_sessions
for all using (owner_id = auth.uid() or public.is_admin())
with check (owner_id = auth.uid() or public.is_admin());

drop policy if exists "segments_own_or_admin" on public.session_segments;
create policy "segments_own_or_admin" on public.session_segments
for all using (
  exists (
    select 1 from public.activity_sessions s
    where s.id = session_id
      and (s.owner_id = auth.uid() or public.is_admin())
  )
) with check (
  exists (
    select 1 from public.activity_sessions s
    where s.id = session_id
      and (s.owner_id = auth.uid() or public.is_admin())
  )
);

drop policy if exists "audit_admin_select" on public.audit_logs;
create policy "audit_admin_select" on public.audit_logs
for select using (public.is_admin());

drop policy if exists "audit_admin_insert" on public.audit_logs;
create policy "audit_admin_insert" on public.audit_logs
for insert with check (public.is_admin());
