from database import init_db, add_vehicle, get_all_vehicles

def main():
    init_db()
    print('\n=== Vehicle Registration System ===')
    print('Commands: add | list | quit\n')

    while True:
        cmd = input('Command: ').strip().lower()

        if cmd == 'add':
            plate = input('Plate number: ').strip().upper()
            owner = input('Owner name: ').strip()
            role  = input('Role (faculty/student/staff/visitor): ').strip().lower()
            auth  = input('Authorized? (y/n): ').strip().lower() == 'y'
            add_vehicle(plate, f'{owner} ({role})', authorized=auth)

        elif cmd == 'list':
            rows = get_all_vehicles()
            if not rows:
                print('No vehicles registered.')
            else:
                print(f'\n{"Plate":<12} {"Owner":<30} {"Authorized":<12} {"Added"}')
                print('-' * 70)
                for row in rows:
                    auth_str = 'YES' if row[2] else 'NO'
                    print(f'{row[0]:<12} {row[1]:<30} {auth_str:<12} {row[3]}')
            print()

        elif cmd == 'quit':
            break

        else:
            print('Unknown command. Use: add | list | quit')

if __name__ == '__main__':
    main()
